"""
Patient-level train / validation / test split.

Authors: Youmna Chalak, Miryam Harajly
Project: Trisomy screening (NIPT) and ultrasound view classification
Written with the help of a generative AI assistant (declared in the README).

Why a patient-level split?
One woman can have several NIPT records (several blood tests). If her records
were in both the training set and the test set, the model would "already know"
her at test time and the test result would look better than it really is.
So we split the PATIENTS, and each patient brings all her records with her.

The same class works for the ultrasound images: give it a scan or patient
identifier for each image instead of the "Pregnant Woman Code".
"""
import random


class PatientSplitter:
    """Splits records into named splits (for example train / val / test).

    - All records of one patient go to the same split (dictionary grouping).
    - Positive and negative patients are split separately (stratified), so that
      every split receives some of the rare positive (trisomy) cases.
    - Sets are used to check that no patient is in two splits.
    """

    def __init__(self, ratios, seed):
        """ratios: dict such as {"train": 0.7, "val": 0.15, "test": 0.15}
        seed:   int, fixes the random shuffle so the split can be repeated."""
        if abs(sum(ratios.values()) - 1.0) > 1e-6:
            raise ValueError(f"The ratios must add up to 1, got {ratios}")
        self.__ratios = dict(ratios)     # private copy, so the caller cannot change it
        self.__seed = seed
        self.__patients_per_split = {}   # filled by split(): {"train": set of patient ids, ...}

    # ------------------------------------------------------------------ public
    def split(self, patient_ids, labels):
        """patient_ids: list of str, one per record
        labels:      list of int (0 or 1), one per record
        Returns a dict: split name -> sorted list of record indices."""
        if len(patient_ids) != len(labels):
            raise ValueError("patient_ids and labels must have the same length")

        groups = self.__group_by_patient(patient_ids)            # {patient: [record indices]}
        positive, negative = self.__positive_and_negative(groups, labels)

        rng = random.Random(self.__seed)                         # own generator: nothing else can change it
        assigned = {name: set() for name in self.__ratios}       # {split name: set of patients}
        for patients in (positive, negative):                    # stratified: each group split on its own
            rng.shuffle(patients)
            self.__cut(patients, assigned)

        self.__check_no_overlap(assigned)
        self.__patients_per_split = assigned

        # Go back from patients to record indices
        return {name: sorted(i for p in pats for i in groups[p])
                for name, pats in assigned.items()}

    def get_patients_per_split(self):
        """Getter: returns a COPY, so the caller cannot change the stored split."""
        return {name: set(pats) for name, pats in self.__patients_per_split.items()}

    def get_ratios(self):
        return dict(self.__ratios)

    # ----------------------------------------------------------------- private
    @staticmethod
    def __group_by_patient(patient_ids):
        """Dictionary: patient id -> list of the positions of her records."""
        groups = {}
        for i, pid in enumerate(patient_ids):
            if pid not in groups:
                groups[pid] = []
            groups[pid].append(i)
        return groups

    @staticmethod
    def __positive_and_negative(groups, labels):
        """A patient is positive if at least one of her records is positive.
        Lists are sorted first, so the shuffle gives the same result every run
        (the order of a dict or a set must never decide the split)."""
        positive = sorted(p for p, idx in groups.items() if any(labels[i] == 1 for i in idx))
        positive_set = set(positive)
        negative = sorted(p for p in groups if p not in positive_set)
        return positive, negative

    def __cut(self, patients, assigned):
        """Cut a shuffled list of patients into consecutive parts, one per split.
        The last split takes what is left, so no patient is lost by rounding."""
        names = list(self.__ratios)
        start = 0
        for k, name in enumerate(names):
            if k == len(names) - 1:
                end = len(patients)
            else:
                end = start + round(self.__ratios[name] * len(patients))
            assigned[name].update(patients[start:end])
            start = end

    @staticmethod
    def __check_no_overlap(assigned):
        """Sets: the intersection of any two splits must be empty."""
        names = list(assigned)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                common = assigned[names[a]] & assigned[names[b]]
                if common:
                    raise RuntimeError(f"Patients in both {names[a]} and {names[b]}: {sorted(common)[:5]}")
