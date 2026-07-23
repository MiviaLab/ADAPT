import yaml
from typing import List

class YAMLLoader:
    def __init__(self, *, config_path="config.yml", key: str = None):
        with open(config_path, 'r') as file:
            self.settings = yaml.safe_load(file)
        
        if key is not None:
            try:
                self.settings = self.settings[key]
            except KeyError:
                raise ValueError(f"Invalid key: {key}. Choose from {list(self.settings.keys())}")
    
    def get_settings(self, keys: list = None):
        if keys is None:
            return self.settings
        
        res = self.settings
        
        for k in keys:
            try:
                res = res[k]
            except KeyError:
                raise KeyError(f"Invalid key: {k}.")
            
        return res

    def _import_class(self, class_path: str):
        parts = class_path.split(".")
        class_name = parts.pop(-1)
        module = ".".join(parts)
        module = __import__(module, fromlist=[class_name])
        return getattr(module, class_name)

    
    def convert_to_obj(self, *args: str, params: dict = None):
        if params:
            for k, v in params.items():
                if isinstance(v, str) and "." in v:
                    params[k] = self._import_class(v)
            return params
        
        return [self._import_class(v) for v in args]


        
def get_callbacks(loader: YAMLLoader, settings: List[dict]) -> list:
    if not settings:
        return None
    
    callbacks = list()
    for params in settings:
        callback = loader.convert_to_obj(params.pop("callback"))[0]

        try:
            callback = callback(**params)
        except TypeError:
            callback = callback()

        callbacks.append(callback)

    return callbacks


        

