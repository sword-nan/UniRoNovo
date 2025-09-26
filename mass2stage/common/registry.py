class Registry[T]: # generic typing
    def __init__(self, name: str):
        self._name = name
        self._registry: dict[str, T] = {}

    def create_instance_by_name(self, class_name: str, *args, **kwargs) -> T:
        if class_name not in self._registry:
            raise ValueError(f"Unknown class name: {class_name}")
        return self._registry[class_name](*args, **kwargs)

    def create_instance_by_choice(self, config: dict, *args, **kwargs) -> T:
        name = config["name"]
        merged_kwargs = {**config[name], **kwargs}
        return self.create_instance_by_name(
            name,
            *args,
            **merged_kwargs
        )

    def __getitem__(self, name: str) -> T:
        return self._registry[name]

    def __repr__(self):
        return f"{self._name}-Registry({self._registry.items()})"

    def __call__(self, class_name: str):
        def decorator(cls: T):
            self._registry[class_name] = cls
            return cls
        return decorator