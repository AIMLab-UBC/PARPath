import sklearn
from data_workflow.meta_data.const_folds.otta_folds import *
from data_workflow.meta_data.const_folds.ovtcga import *
from data_workflow.meta_data.const_folds.natgen_folds import *


def otta_folded_study_ids(k):
    if k == 1:
        return [(OTTA_1_FOLD_TRAIN, OTTA_1_FOLD_TEST)]
    if k == 3:
        return [(OTTA_3_FOLD_0_TRAIN, OTTA_3_FOLD_0_TEST), (OTTA_3_FOLD_1_TRAIN, OTTA_3_FOLD_1_TEST),
                (OTTA_3_FOLD_2_TRAIN, OTTA_3_FOLD_2_TEST)]
    return None

def ovtcga_diagnostic_folded_study_ids(k, cls_field):
    if k == 5 and cls_field == 'fbi':
        return [(OVTCGA_DIAGNOSTIC_5_FOLD_0_TRAIN_FBI, OVTCGA_DIAGNOSTIC_5_FOLD_0_TEST_FBI), (OVTCGA_DIAGNOSTIC_5_FOLD_1_TRAIN_FBI, OVTCGA_DIAGNOSTIC_5_FOLD_1_TEST_FBI), (OVTCGA_DIAGNOSTIC_5_FOLD_2_TRAIN_FBI, OVTCGA_DIAGNOSTIC_5_FOLD_2_TEST_FBI), (OVTCGA_DIAGNOSTIC_5_FOLD_3_TRAIN_FBI, OVTCGA_DIAGNOSTIC_5_FOLD_3_TEST_FBI), (OVTCGA_DIAGNOSTIC_5_FOLD_4_TRAIN_FBI, OVTCGA_DIAGNOSTIC_5_FOLD_4_TEST_FBI)]
    if k == 5 and cls_field is None:
        return [(OVTCGA_DIAGNOSTIC_5_FOLD_0_TRAIN_SURV, OVTCGA_DIAGNOSTIC_5_FOLD_0_TEST_SURV), (OVTCGA_DIAGNOSTIC_5_FOLD_1_TRAIN_SURV, OVTCGA_DIAGNOSTIC_5_FOLD_1_TEST_SURV), (OVTCGA_DIAGNOSTIC_5_FOLD_2_TRAIN_SURV, OVTCGA_DIAGNOSTIC_5_FOLD_2_TEST_SURV), (OVTCGA_DIAGNOSTIC_5_FOLD_3_TRAIN_SURV, OVTCGA_DIAGNOSTIC_5_FOLD_3_TEST_SURV), (OVTCGA_DIAGNOSTIC_5_FOLD_4_TRAIN_SURV, OVTCGA_DIAGNOSTIC_5_FOLD_4_TEST_SURV)]
    raise RuntimeError('just raising the error to show that the predeifned ovtcga cohort has not been set up yet.')


def ovtcga_folded_study_ids(k, cls_field, trial_test):
    if k == 2 and cls_field == 'stage':
        return [(OVTCGA_DIAGNOSTIC_FOLD_0_TRAIN_STAGE, OVTCGA_DIAGNOSTIC_FOLD_0_TEST_STAGE), (OVTCGA_DIAGNOSTIC_FOLD_1_TRAIN_STAGE, OVTCGA_DIAGNOSTIC_FOLD_1_TEST_STAGE)]
    if k == 2 and cls_field == 'molecular':
        return [(OVTCGA_DIAGNOSTIC_FOLD_0_TRAIN_MOLECULAR, OVTCGA_DIAGNOSTIC_FOLD_0_TEST_MOLECULAR), (OVTCGA_DIAGNOSTIC_FOLD_1_TRAIN_MOLECULAR, OVTCGA_DIAGNOSTIC_FOLD_1_TEST_MOLECULAR)]
    if k == 5 and cls_field == 'fbi' and not trial_test:
        return [(OVTCGA_5_FOLD_0_TRAIN_FBI, OVTCGA_5_FOLD_0_TEST_FBI), (OVTCGA_5_FOLD_1_TRAIN_FBI, OVTCGA_5_FOLD_1_TEST_FBI), (OVTCGA_5_FOLD_2_TRAIN_FBI, OVTCGA_5_FOLD_2_TEST_FBI), (OVTCGA_5_FOLD_3_TRAIN_FBI, OVTCGA_5_FOLD_3_TEST_FBI), (OVTCGA_5_FOLD_4_TRAIN_FBI, OVTCGA_5_FOLD_4_TEST_FBI)]
    if k == 5 and cls_field == 'fbi' and trial_test:
        return [(OVTCGA_5_FOLD_0_TRAIN_FBI_TRIAL_RUN, OVTCGA_5_FOLD_0_TEST_FBI_TRIAL_RUN), (OVTCGA_5_FOLD_1_TRAIN_FBI_TRIAL_RUN, OVTCGA_5_FOLD_1_TEST_FBI_TRIAL_RUN), (OVTCGA_5_FOLD_2_TRAIN_FBI_TRIAL_RUN, OVTCGA_5_FOLD_2_TEST_FBI_TRIAL_RUN), (OVTCGA_5_FOLD_3_TRAIN_FBI_TRIAL_RUN, OVTCGA_5_FOLD_3_TEST_FBI_TRIAL_RUN), (OVTCGA_5_FOLD_4_TRAIN_FBI_TRIAL_RUN, OVTCGA_5_FOLD_4_TEST_FBI_TRIAL_RUN)]
    if k == 5 and cls_field is None:
        return [(OVTCGA_5_FOLD_0_TRAIN_SURV, OVTCGA_5_FOLD_0_TEST_SURV), (OVTCGA_5_FOLD_1_TRAIN_SURV, OVTCGA_5_FOLD_1_TEST_SURV), (OVTCGA_5_FOLD_2_TRAIN_SURV, OVTCGA_5_FOLD_2_TEST_SURV), (OVTCGA_5_FOLD_3_TRAIN_SURV, OVTCGA_5_FOLD_3_TEST_SURV), (OVTCGA_5_FOLD_4_TRAIN_SURV, OVTCGA_5_FOLD_4_TEST_SURV)]
    if k == 3 and cls_field == 'fbi' and not trial_test:
        return [(OVTCGA_3_FOLD_0_TRAIN_FBI, OVTCGA_3_FOLD_0_TEST_FBI), (OVTCGA_3_FOLD_1_TRAIN_FBI, OVTCGA_3_FOLD_1_TEST_FBI), (OVTCGA_3_FOLD_2_TRAIN_FBI, OVTCGA_3_FOLD_2_TEST_FBI)]
    raise RuntimeError('just raising the error to show that the predeifned ovtcga cohort has not been set up yet.')
    return None

def natgen_folded_study_ids(k, hedlout):
    if k == 5:
        if hedlout:
            return [(NATGEN_5_FOLD_0_TRAIN, NATGEN_5_FOLD_0_TEST), (NATGEN_5_FOLD_1_TRAIN, NATGEN_5_FOLD_1_TEST), (NATGEN_5_FOLD_2_TRAIN, NATGEN_5_FOLD_2_TEST), (NATGEN_5_FOLD_3_TRAIN, NATGEN_5_FOLD_3_TEST), (NATGEN_5_FOLD_4_TRAIN, NATGEN_5_FOLD_4_TEST)]
        else:
            return [(NATGEN_5_FOLD_0_TRAIN_WHOLE, NATGEN_5_FOLD_0_TEST_WHOLE), (NATGEN_5_FOLD_1_TRAIN_WHOLE, NATGEN_5_FOLD_1_TEST_WHOLE), (NATGEN_5_FOLD_2_TRAIN_WHOLE, NATGEN_5_FOLD_2_TEST_WHOLE), (NATGEN_5_FOLD_3_TRAIN_WHOLE, NATGEN_5_FOLD_3_TEST_WHOLE), (NATGEN_5_FOLD_4_TRAIN_WHOLE, NATGEN_5_FOLD_4_TEST_WHOLE)]
    if k == 3:
        if hedlout:
            return [(NATGEN_3_FOLD_0_TRAIN, NATGEN_3_FOLD_0_TEST), (NATGEN_3_FOLD_1_TRAIN, NATGEN_3_FOLD_1_TEST), (NATGEN_3_FOLD_2_TRAIN, NATGEN_3_FOLD_2_TEST)]
        else:
            return [(NATGEN_3_FOLD_0_TRAIN_WHOLE, NATGEN_3_FOLD_0_TEST_WHOLE), (NATGEN_3_FOLD_1_TRAIN_WHOLE, NATGEN_3_FOLD_1_TEST_WHOLE), (NATGEN_3_FOLD_2_TRAIN_WHOLE, NATGEN_3_FOLD_2_TEST_WHOLE)]
    if k == 1:
        return [(NATGEN_1_FOLD_0_TRAIN, NATGEN_1_FOLD_0_TEST)]
    return None


def create_folds(study_ids, k):
    import sys
    import numpy
    numpy.set_printoptions(threshold=sys.maxsize)
    folds = []
    for i, (train_idx, test_idx) in enumerate(sklearn.model_selection.KFold(n_splits=k, shuffle=False).split(study_ids)):
        print(f'fold {i}, train_idx: {repr(study_ids[train_idx])}, test_idx: {repr(study_ids[test_idx])}')
        folds.append((study_ids[train_idx], study_ids[test_idx]))
    return folds


def get_folded_study_ids(study_ids, k, dataset_name, heldout, cls_field, trial_run):
    dataset_name = dataset_name.lower()
    folds = None
    if k == 0:
        return [(study_ids, None)]
    if dataset_name == 'otta' and not heldout:
        folds = otta_folded_study_ids(k)
    # if dataset_name == 'ovtcga_diagnostic' or dataset_name == 'ovtcga_diagnostic_224':
    #     folds = ovtcga_diagnostic_folded_study_ids(k, cls_field)
    if dataset_name.startswith('ovtcga') and not heldout:
        folds = ovtcga_folded_study_ids(k, cls_field, trial_run)
    if dataset_name.startswith('natgen'):
        folds = natgen_folded_study_ids(k, heldout)
    if folds is None:
        folds = create_folds(study_ids, k)
    return folds


def get_heldout_study_ids(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == 'otta':
        # return {'HAW': OTTA_1_FOLD_RANDOM_HELDOUT_1, 'SEA': OTTA_1_FOLD_RANDOM_HELDOUT_2}
        # return {'HAW': OTTA_1_FOLD_HAW_HELDOUT, 'SEA': OTTA_1_FOLD_SEA_HELDOUT}
        return {
            OTTA_1_FOLD_HELDOUT_1_NAME: OTTA_1_FOLD_HELDOUT_1_KEY, 
            OTTA_1_FOLD_HELDOUT_2_NAME: OTTA_1_FOLD_HELDOUT_2_KEY
            }
    if dataset_name.startswith('natgen'):
        return {
            "montreal": NATGEN_HELDOUT_TEST_MONTREAL
        }
    if dataset_name.startswith('ovtcga'):
        return {
            "heldout": OVTCGA_DIAGNOSTIC_5_FOLD_HELDOUT_SURV
        }

    return None


def get_heldout_training_study_ids(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == 'otta':
        # return {'HAW': OTTA_1_FOLD_RANDOM_HELDOUT_1, 'SEA': OTTA_1_FOLD_RANDOM_HELDOUT_2}
        return OTTA_1_FOLD_TRAIN_HELDOUT
    if dataset_name.startswith('natgen'):
        return NATGEN_HELDOUT_TRAIN_ALLEN_NATGEN
    if dataset_name.startswith('ovtcga'):
        # return OVTCGA_NOT_CENTER_24_61
        return OVTCGA_NOT_CENTER_13_24
    return None
