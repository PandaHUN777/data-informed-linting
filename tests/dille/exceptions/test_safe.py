from dille.exceptions import DilleException
from dille.exceptions.safe import create_shared_log_file, get_shared_log_file, safe, set_global_run_safe, set_write_error_log


def test_safe():
    set_global_run_safe(True)
    try:
        result = __generally_angry_method()
        assert result is None
    except DilleException:
        assert False, "This should not raise an exception"


def test_unsafe():
    set_global_run_safe(False)
    try:
        __generally_angry_method()
        assert False, "This should throw an exception"
    except DilleException:
        pass


def test_unsafe_with_args():
    set_global_run_safe(False)
    try:
        __generally_angry_method_with_args("test")
        assert False, "This should throw an exception"
    except DilleException:
        pass


def test_unsafe_with_class():
    set_global_run_safe(False)
    try:
        obj = _GenerallyAngryClass()
        obj.generally_angry_method_with_args("test")
        assert False, "This should throw an exception"
    except DilleException:
        pass


def test_write_to_automatically_created_file():
    @safe
    def __my_angry_method():
        raise DilleException("test_write_to_automatically_created_file")

    set_global_run_safe(True)
    set_write_error_log(write_error_log=True)
    __my_angry_method()
    log_file = get_shared_log_file()
    with open(log_file.name, "r") as log_file:
        contents = log_file.read()
    assert len(contents) > 0
    assert 'raise DilleException("test_write_to_automatically_created_file")' in contents
    return log_file.name


def test_write_to_self_created_file():
    @safe
    def __my_angry_method():
        raise DilleException("test_write_to_self_created_file")

    auto_name = test_write_to_automatically_created_file()

    set_global_run_safe(True)
    set_write_error_log(write_error_log=True)
    log_file = create_shared_log_file()
    assert auto_name != log_file.name, "Expected different name for manually created log."
    with open(log_file.name, "r") as log_file:
        contents = log_file.read()
    assert len(contents) == 0, "Expected new log file to be empty."
    __my_angry_method()
    with open(log_file.name, "r") as log_file:
        contents = log_file.read()
    assert len(contents) > 0
    assert 'raise DilleException("test_write_to_self_created_file")' in contents


def test_does_not_write_to_file_when_error_log_is_disabled():
    @safe
    def __my_angry_method():
        raise DilleException("test_does_not_write_to_file_when_error_log_is_disabled")

    set_global_run_safe(True)
    set_write_error_log(write_error_log=False)
    log_file = create_shared_log_file()
    result = __my_angry_method()
    assert result is None
    with open(log_file.name, "r") as log_file:
        contents = log_file.read()
    assert len(contents) == 0, "Expected no error log to be written."


@safe
def __generally_angry_method():
    raise DilleException("Test exception")


@safe
def __generally_angry_method_with_args(some_parameter: str):
    raise DilleException("Test exception", some_parameter)


class _GenerallyAngryClass:
    @safe
    def generally_angry_method_with_args(self, some_parameter: str):
        raise DilleException("Test exception", some_parameter)
