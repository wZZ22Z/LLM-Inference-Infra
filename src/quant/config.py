class QuantizationConfig:
    def __init__(self, enabled, qdtype, granularity, scheme):
        self.enabled = enabled
        self.qdtype = qdtype
        self.granularity = granularity
        self.scheme = scheme