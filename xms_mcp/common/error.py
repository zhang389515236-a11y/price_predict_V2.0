class CommonError(Exception):
    """通用错误基类"""
    pass


class PredictError(CommonError):
    """预测错误"""
    pass


class PredictTimeOutError(CommonError):
    """预测超时错误"""
    pass


class PredictStateError(CommonError):
    """预测状态错误"""
    pass
