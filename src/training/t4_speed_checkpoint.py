"""Original full checkpoint payload, optimized filesystem rotation only."""
import random
import numpy as np
import torch
from src.utils.t4_speed_io import commit_file


def save_checkpoint(path,model,optimizer,scheduler,*,epoch,best_wer,identity,config,
                    bad_epochs=0,scaler=None,training_progress=None):
    payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(),epoch=epoch,best_wer=best_wer,
                 bad_epochs=bad_epochs,amp_scaler=scaler.state_dict() if scaler is not None else None,
                 training_progress=training_progress,identity=identity,config=config,
                 python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                 torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    return commit_file(path,lambda stream:torch.save(payload,stream))
