import sympy as sp

class NamedParameters:
    def __init__(self, para_names: list[str]):
        self.para_names = para_names
        self.para_map = {}

        for i, p in enumerate(self.para_names, start=1):
            symb = sp.Symbol(f"x{i}", real=True)
            p = p.replace("[", "_").replace("]", "")
            self.para_map[p] = symb

    def __getattr__(self, name) -> "sp.Symbol":  #type: ignore
        if  (v:= self.para_map.get(name)):
            return v
        else:
            raise AttributeError(name)

    @property
    def N(self):
        return len(self.para_names)

    def extract_from_dict(self, d: dict) -> list:
        res = []
        for key in self.para_names:
            if key.endswith(']') and '[' in key:
                # Extract base key and index from something like "bb_center[0]"
                base_key, index_part = key.rsplit('[', 1)
                index = int(index_part.rstrip(']'))
                parameter_value = d[base_key][index]
            else:
                parameter_value = d[key]
            assert isinstance(parameter_value, (int, float))
            res.append(parameter_value)

        return res
