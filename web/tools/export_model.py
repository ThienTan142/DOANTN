"""Export one frozen checkpoint for browser inference; no training or test access."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def repair_dynamic_attention_shapes(graph):
    """Lower legacy MHA K/V reshape to inferred T; do not touch model weights.

    Torch 2.7 legacy export bakes the dummy source length into the K/V views.
    Only their unique leading shape constant is replaced; all other dimensions
    and the complete attention computation remain unchanged. Batch stays one.
    """
    import numpy as np
    import onnx
    producers = {o: n for n in graph.graph.node for o in n.output}
    repaired = []
    for block in range(4):
        for suffix in ('Reshape_4', 'Reshape_5'):
            name = f'/blocks.{block}/attn/{suffix}'
            node = next(n for n in graph.graph.node if n.name == name)
            concat = producers[node.input[1]]
            assert concat.op_type == 'Concat'
            constant = producers[concat.input[0]]
            assert constant.op_type == 'Constant'
            tensor = constant.attribute[0].t
            assert onnx.numpy_helper.to_array(tensor).tolist() == [16]
            assert sum(constant.output[0] in n.input for n in graph.graph.node) == 1
            tensor.CopyFrom(onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64)))
            repaired.append(name)
    return repaired


def main(args):
    import psutil
    if psutil.virtual_memory().available < 1500 * 2**20:
        raise RuntimeError('RAM_START_GUARD_1500_MIB')
    sys.path.insert(0, str(args.project_root))
    import numpy as np
    import torch
    import onnx
    from src.models import build_model
    from src.decoding.greedy_decoder import greedy_decode

    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    protocol = json.loads((args.project_root/'configs/final_test/FINAL_TEST_PROTOCOL.json').read_text(encoding='utf-8'))
    selected = protocol['models'][args.model]
    checkpoint = args.checkpoint_root/args.model/'best.pt'
    assert digest(checkpoint) == selected['checkpoint_sha256']
    assert digest(args.project_root/'data/vocabulary.json') == protocol['identities']['vocabulary']
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert payload['identity']['variant'] == args.model
    assert payload['identity']['vocabulary_sha256'] == protocol['identities']['vocabulary']
    vocab = json.loads((args.project_root/'data/vocabulary.json').read_text(encoding='utf-8'))
    model = build_model(args.model, len(vocab['gloss_to_id']), payload['config']['training']['dropout'])
    model.load_state_dict(payload['model'], strict=True)
    model.eval()
    del payload
    gc.collect()
    folder = args.site_root/'dist/models'/args.model
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'model.onnx'
    if target.exists():
        raise FileExistsError('Export exists; preserve it and choose a new destination or verify its report.')
    dummy = torch.zeros(1, 16, 137, 7, dtype=torch.float32)
    dummy[:, :, :, 3] = 1
    temporary = folder/'export.onnx'
    start = time.monotonic()
    torch.onnx.export(model, (dummy, torch.tensor([16], dtype=torch.int64)), temporary,
        input_names=['features', 'lengths'], output_names=['logits', 'output_lengths'],
        dynamic_axes={'features': {1: 'frames'}, 'logits': {1: 'frames'}},
        opset_version=17, dynamo=False, do_constant_folding=True)
    graph = onnx.load(temporary)
    repaired_shapes = repair_dynamic_attention_shapes(graph) if args.model == 'model3' else []
    files = []
    if temporary.stat().st_size > 20 * 2**20:
        shard = None
        shard_path = None
        offset = 0
        index = -1
        for tensor in graph.graph.initializer:
            raw = tensor.raw_data
            if len(raw) < 128:
                continue
            if shard is None or offset + len(raw) > 16 * 2**20:
                if shard:
                    shard.close()
                    files.append(shard_path)
                index += 1
                shard_path = folder/f'weights-{index:02d}.bin'
                shard = shard_path.open('xb')
                offset = 0
            onnx.external_data_helper.set_external_data(tensor, shard_path.name, offset=offset, length=len(raw))
            shard.write(raw)
            offset += len(raw)
            tensor.ClearField('raw_data')
        if shard:
            shard.close()
            files.append(shard_path)
    target.write_bytes(graph.SerializeToString())
    del graph
    onnx.checker.check_model(str(target))
    # Keep the original export outside deployable assets for provenance.
    private = args.validation_root/args.model
    private.mkdir(parents=True, exist_ok=True)
    temporary.replace(private/'original_export.onnx')
    reference = []
    for sample in sorted(args.validation_root.glob('validation_*.npy')):
        features = np.load(sample, allow_pickle=False)
        assert features.shape[1:] == (137, 7) and np.isfinite(features).all()
        with torch.inference_mode():
            logits, lengths = model(torch.from_numpy(features).unsqueeze(0), torch.tensor([len(features)]))
        assert torch.isfinite(logits).all()
        np.save(private/(sample.stem+'_logits.npy'), logits.numpy(), allow_pickle=False)
        reference.append({'sample': sample.name, 'frames': len(features),
                          'greedy_ids': greedy_decode(logits, lengths)[0]})
        del features, logits, lengths
        gc.collect()
        if psutil.virtual_memory().available < 512*2**20:
            raise RuntimeError('RAM_RUNTIME_GUARD_512_MIB')
    record = {'model': args.model, 'selected_epoch': selected['selected_epoch'],
              'checkpoint_sha256': selected['checkpoint_sha256'], 'model_sha256': digest(target),
              'model_bytes': target.stat().st_size,
              'external_files': [{'name': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files],
              'reference': reference, 'source_architecture_sha256': digest(args.project_root/'src/models/architectures.py'),
              'dynamic_attention_shape_repairs': repaired_shapes,
              'precision': 'FP32', 'opset': 17, 'torch': torch.__version__, 'onnx': onnx.__version__,
              'parameters': sum(p.numel() for p in model.parameters()), 'seconds': time.monotonic()-start,
              'status': 'EXPORTED_AWAITING_WASM_PARITY', 'test_used': False, 'optimizer_updates': 0}
    (private/'export.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['project-root', 'checkpoint-root', 'site-root', 'validation-root']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--model', choices=['model1', 'model2', 'model3'], required=True)
    main(p.parse_args())
