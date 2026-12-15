class TwoTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return self.transform(x), self.transform(x)

    def apply_with_replay(self, x):
        """Apply two independent draws and return (views, replay_states)."""
        apply = getattr(self.transform, "apply_with_replay", None)
        if callable(apply):
            t1, r1 = apply(x)
            t2, r2 = apply(x)
            return (t1, t2), (r1, r2)
        return self(x), (None, None)

    def replay(self, x, replay_info):
        """Re-apply the recorded draws to a paired image."""
        inner_replay = getattr(self.transform, "replay", None)
        if callable(inner_replay):
            if isinstance(replay_info, (list, tuple)):
                return tuple(inner_replay(x, r) for r in replay_info)
            return (
                inner_replay(x, replay_info),
                inner_replay(x, replay_info),
            )
        if self.transform is None:
            return x, x
        return self.transform(x), self.transform(x)
