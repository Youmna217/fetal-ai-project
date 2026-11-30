"""Tests for the patient-level split. Authors: Youmna Chalak, Miryam Harajly"""
from prenatal_ai.splitting import PatientSplitter

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def make_records():
    # 40 patients, each with 1 to 3 records; patients 0..7 are positive
    patient_ids, labels = [], []
    for p in range(40):
        for _ in range(1 + p % 3):
            patient_ids.append(f"B{p:03d}")
            labels.append(1 if p < 8 else 0)
    return patient_ids, labels


def test_no_patient_in_two_splits():
    ids, labels = make_records()
    splitter = PatientSplitter(RATIOS, seed=0)
    parts = splitter.split(ids, labels)
    patients = {name: {ids[i] for i in idx} for name, idx in parts.items()}
    assert patients["train"].isdisjoint(patients["val"])
    assert patients["train"].isdisjoint(patients["test"])
    assert patients["val"].isdisjoint(patients["test"])


def test_every_record_used_once():
    ids, labels = make_records()
    parts = PatientSplitter(RATIOS, seed=0).split(ids, labels)
    all_idx = parts["train"] + parts["val"] + parts["test"]
    assert sorted(all_idx) == list(range(len(ids)))


def test_same_seed_same_split_and_positives_everywhere():
    ids, labels = make_records()
    a = PatientSplitter(RATIOS, seed=7).split(ids, labels)
    b = PatientSplitter(RATIOS, seed=7).split(ids, labels)
    assert a == b
    for idx in a.values():
        assert any(labels[i] == 1 for i in idx)   # stratified: each split has positives


def test_getter_returns_a_copy():
    ids, labels = make_records()
    splitter = PatientSplitter(RATIOS, seed=0)
    splitter.split(ids, labels)
    copy = splitter.get_patients_per_split()
    copy["train"].clear()
    assert len(splitter.get_patients_per_split()["train"]) > 0
