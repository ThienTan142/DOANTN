from scripts.build_splits import split_rows


def row(sentence, gloss, recording):
    return {"Sentence_video_path": f"{recording}.mp4", "ID_video": recording,
            "ID_sentence": sentence, "group": "G", "view": "front", "scene": "lab",
            "video_belong_id": recording, "Sentence": sentence,
            "Sign_sentence": gloss, "Category": "daily"}


def test_connected_groups_and_train_only_vocabulary():
    rows = [row("one", "TÔI | ĐI", "1"), row("one", "TÔI | ĐI", "2"),
            row("two", "BẠN | ĐI", "3"), row("three", "NGÀY MAI | ĂN", "4"),
            row("four", "TÔI | ĂN", "5")]
    splits, details = split_rows(rows)
    memberships = [name for name, items in splits.items() for item in items if item["ID_sentence"] == "one"]
    assert len(set(memberships)) == 1
    assert len({id(item) for items in splits.values() for item in items}) == len(rows)
    assert details["report"]["test_tensor_accessed"] is False
