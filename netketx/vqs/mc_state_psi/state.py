from netket.vqs import MCState as MCState


class MCStatePsi(MCState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
