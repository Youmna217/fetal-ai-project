"""
Patient-level training, validation and test splitting.

Authors: Youmna Chalak, Miryam Harajly
Project: Trisomy screening (NIPT) and ultrasound view classification

Why do we use a patient-level split?

In our NIPT dataset, a woman may have several records corresponding
to different blood tests. If we allowed records from the same patient
to appear in both the training and test sets, our model could benefit
from information about a patient it has already encountered during
training. This could lead to overly optimistic evaluation results.

To prevent this type of data leakage, we split our dataset at the
patient level rather than the record level. We ensure that all records
belonging to the same patient are assigned to the same split.

We also design this class to be reusable for our ultrasound dataset.
Instead of providing the "Pregnant Woman Code", we can provide
an image, scan or patient identifier, depending on the available
information in the dataset.
"""
import random


# Our patient-level dataset splitting class

class PatientSplitter:
    """
    We use this class to divide our dataset into named splits,
    such as training, validation and test sets.

    Our splitting procedure follows three main principles:

    - We group all records belonging to the same patient using
      a dictionary and assign them to the same split.

    - We separate positive and negative patients before splitting
      them to preserve the class distribution as much as possible,
      particularly because positive trisomy cases are rare.

    - We use sets to verify that no patient appears in more
      than one split.
    """

    def __init__(self, ratios, seed):
        """
        We initialize our splitting procedure using the desired
        proportions and a random seed.

        The ratios parameter is a dictionary specifying the
        proportion assigned to each split, for example:
        {"train": 0.7, "val": 0.15, "test": 0.15}.

        We use a fixed random seed to ensure that our splitting
        procedure is reproducible across different executions.
        """
        if abs(sum(ratios.values()) - 1.0) > 1e-6:
            raise ValueError(f"The ratios must add up to 1, got {ratios}")
        self.__ratios = dict(ratios)     # We store a private copy to protect our configuration
        self.__seed = seed
        self.__patients_per_split = {}   # We store the patient identifiers assigned to each split

    # ------------------------------------------------------------------ Public methods

    def split(self, patient_ids, labels):
        """
        We divide our records into the specified dataset splits
        while preserving patient-level separation.

        The patient_ids parameter contains one patient identifier
        per record.

        The labels parameter contains one binary label (0 or 1)
        per record.

        We return a dictionary associating each split name with
        a sorted list of its corresponding record indices.
        """
        if len(patient_ids) != len(labels):
            raise ValueError("patient_ids and labels must have the same length")

        groups = self.__group_by_patient(patient_ids)            # We associate each patient with her record indices
        positive, negative = self.__positive_and_negative(groups, labels)

        rng = random.Random(self.__seed)                         # We use an independent random generator for reproducibility
        assigned = {name: set() for name in self.__ratios}       # We initialize a set of patients for each split
        for patients in (positive, negative):                    # We split positive and negative patients separately
            rng.shuffle(patients)
            self.__cut(patients, assigned)

        self.__check_no_overlap(assigned)
        self.__patients_per_split = assigned

        # We retrieve the original record indices associated
        # with the patients assigned to each split.
        return {name: sorted(i for p in pats for i in groups[p])
                for name, pats in assigned.items()}

    def get_patients_per_split(self):
        """
        We return a copy of the patient identifiers assigned
        to each split.

        By returning a copy, we prevent external modifications
        from affecting our stored splitting results.
        """
        return {name: set(pats) for name, pats in self.__patients_per_split.items()}

    def get_ratios(self):
        """
        We return a copy of the proportions used to divide
        our dataset into the different splits.
        """
        return dict(self.__ratios)

    # ----------------------------------------------------------------- Private methods

    @staticmethod
    def __group_by_patient(patient_ids):
        """
        We group the records according to their patient identifiers
        using a dictionary.

        Each key represents a patient identifier, and its
        corresponding value contains the indices of all records
        belonging to that patient.
        """
        groups = {}
        for i, pid in enumerate(patient_ids):
            if pid not in groups:
                groups[pid] = []
            groups[pid].append(i)
        return groups

    @staticmethod
    def __positive_and_negative(groups, labels):
        """
        We consider a patient positive if at least one of her
        records has a positive classification label.

        We separate our patients into positive and negative groups
        to perform stratified splitting and preserve the class
        distribution as much as possible.

        We sort both groups before shuffling them to ensure that
        the results remain reproducible and do not depend on
        the ordering of dictionaries or sets.
        """
        positive = sorted(p for p, idx in groups.items() if any(labels[i] == 1 for i in idx))
        positive_set = set(positive)
        negative = sorted(p for p in groups if p not in positive_set)
        return positive, negative

    def __cut(self, patients, assigned):
        """
        We divide a shuffled list of patients into consecutive
        groups according to the proportions specified in our
        configuration.

        We assign all remaining patients to the final split
        to ensure that no patient is lost due to rounding.
        """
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
        """
        We verify that our dataset splits are mutually exclusive
        at the patient level.

        We compute the intersection between every pair of splits
        using sets. Each intersection must be empty.

        If we identify a patient appearing in more than one split,
        we raise an error to prevent data leakage in our experiments.
        """
        names = list(assigned)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                common = assigned[names[a]] & assigned[names[b]]
                if common:
                    raise RuntimeError(f"Patients in both {names[a]} and {names[b]}: {sorted(common)[:5]}")
