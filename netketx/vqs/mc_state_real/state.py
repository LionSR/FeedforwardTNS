
from netket.vqs import MCState as MCState

class MCStateReal(MCState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
