import datetime

_RealDate = datetime.date


class _BoardDate(_RealDate):
    @classmethod
    def today(cls):
        return cls(2026, 12, 19)


datetime.date = _BoardDate
