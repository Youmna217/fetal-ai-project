"""
Authors: Youmna Chalak, Miryam Harajly

We test our patient-level splitting procedure to ensure that
our training, validation and test sets are correctly constructed.

We verify that there is no patient overlap between the splits,
that every record is used exactly once and that our splitting
procedure is reproducible and preserves positive samples.
"""

from prenatal_ai.splitting import PatientSplitter

# We define the proportions of our training, validation and test sets.
RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def make_records():
    '''
        We generate synthetic patient records with known labels
        to verify our patient-level splitting procedure.

        Our synthetic dataset contains 40 patients, each having
        between one and three records.

        We assign positive labels to the first eight patients
        and negative labels to the remaining patients.
    '''

    patient_ids, labels = [], []
    for p in range(40):
        for _ in range(1 + p % 3):
            patient_ids.append(f"B{p:03d}")
            labels.append(1 if p < 8 else 0)
    return patient_ids, labels


def test_no_patient_in_two_splits():
    '''
        We verify that each patient belongs exclusively to one
        of our training, validation or test sets.

        This is particularly important for our NIPT dataset,
        where multiple records can belong to the same patient.

        By preventing patient overlap, we avoid data leakage
        between our dataset splits.
    '''

    ids, labels = make_records()
    splitter = PatientSplitter(RATIOS, seed=0)
    parts = splitter.split(ids, labels)

    # We retrieve the unique patient identifiers in each split.
    patients = {name: {ids[i] for i in idx} for name, idx in parts.items()}

    # We verify that there are no common patients between any two splits.
    assert patients["train"].isdisjoint(patients["val"])
    assert patients["train"].isdisjoint(patients["test"])
    assert patients["val"].isdisjoint(patients["test"])


def test_every_record_used_once():
    '''
        We verify that every record in our original dataset
        is assigned to exactly one of the three splits.

        This ensures that no records are lost or duplicated
        during our splitting procedure.
    '''

    ids, labels = make_records()
    parts = PatientSplitter(RATIOS, seed=0).split(ids, labels)

    # We combine the record indices from all three splits.
    all_idx = parts["train"] + parts["val"] + parts["test"]

    # We compare the combined indices with the original dataset indices.
    assert sorted(all_idx) == list(range(len(ids)))


def test_same_seed_same_split_and_positives_everywhere():
    '''
        We verify the reproducibility of our splitting procedure
        by performing it twice using the same random seed.

        We also check that our stratified splitting procedure
        includes positive samples in each dataset split.

        This is important for evaluating our classification
        models on an imbalanced dataset.
    '''

    ids, labels = make_records()

    # We perform two independent splits using the same random seed.
    a = PatientSplitter(RATIOS, seed=7).split(ids, labels)
    b = PatientSplitter(RATIOS, seed=7).split(ids, labels)

    # We expect both splitting procedures to produce identical results.
    assert a == b

    # We verify that each split contains at least one positive sample.
    for idx in a.values():
        assert any(labels[i] == 1 for i in idx)


def test_getter_returns_a_copy():
    '''
        We verify that our getter returns a copy of the patient
        information rather than exposing the internal data directly.

        This prevents external modifications from accidentally
        changing the patient assignments stored in our splitter.
    '''

    ids, labels = make_records()
    splitter = PatientSplitter(RATIOS, seed=0)
    splitter.split(ids, labels)

    # We retrieve a copy of our patient assignments.
    copy = splitter.get_patients_per_split()

    # We modify the returned copy by removing its training patients.
    copy["train"].clear()

    # We verify that our splitter still retains its original
    # training patient assignments despite the external modification.
    assert len(splitter.get_patients_per_split()["train"]) > 0