import importlib


def _assert_registration_removed(module_name):
    sm = importlib.import_module(module_name)
    assert not hasattr(sm, 'register_output')


def test_detector_aux_copy_has_no_registration_helper():
    _assert_registration_removed('meterwatch.detection.hybrid_detector_aux.shared_memory')


def test_judge_aux_copy_has_no_registration_helper():
    _assert_registration_removed('meterwatch.detection.llm_judge_aux.shared_memory')
