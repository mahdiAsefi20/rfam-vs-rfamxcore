import pytest

from registry import Registry


def test_register_and_retrieve():
    registry = Registry()
    @registry.register("my_component")
    class MyComponent:
        pass
    assert registry.get("my_component") is MyComponent


def test_list_registered():
    registry = Registry()
    @registry.register("comp_a")
    class CompA:
        pass
    @registry.register("comp_b")
    class CompB:
        pass
    names = registry.list()
    assert "comp_a" in names
    assert "comp_b" in names
    assert len(names) == 2


def test_duplicate_registration_raises():
    registry = Registry()
    @registry.register("dup")
    class ClassA:
        pass
    with pytest.raises(ValueError, match="dup"):
        @registry.register("dup")
        class ClassB:
            pass


def test_unknown_name_raises():
    registry = Registry()
    with pytest.raises(KeyError):
        registry.get("does_not_exist")


def test_all_five_registries_exist():
    from registry import ATTENTIONS, BACKBONES, DATASETS, FUSIONS, LOSSES
    assert isinstance(BACKBONES, Registry)
    assert isinstance(ATTENTIONS, Registry)
    assert isinstance(FUSIONS, Registry)
    assert isinstance(LOSSES, Registry)
    assert isinstance(DATASETS, Registry)
