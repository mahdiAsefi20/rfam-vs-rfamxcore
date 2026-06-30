class Registry:
    def __init__(self):
        self._registry = {}

    def register(self, name):
        def decorator(cls):
            if name in self._registry:
                raise ValueError(f"'{name}' is already registered")
            self._registry[name] = cls
            return cls
        return decorator

    def get(self, name):
        if name not in self._registry:
            available = ", ".join(self.list())
            raise KeyError(f"'{name}' not found. Available: {available}")
        return self._registry[name]

    def list(self):
        return list(self._registry.keys())


BACKBONES = Registry()
ATTENTIONS = Registry()
FUSIONS = Registry()
LOSSES = Registry()
DATASETS = Registry()
