"""结构化异常定义：严格区分未支持语法、内存违规与协议违规。"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Origin:
    file: str
    line: int

    def __str__(self) -> str:
        return f"{self.file}:{self.line}"


class SymCheckError(Exception):
    """验证器基础异常。"""

    def __init__(self, code: str, message: str, origin: Optional[Origin] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.origin = origin


class UnsupportedConstructError(SymCheckError):
    """遇到未建模的算子、类型或控制流，安全降级为 UNSUPPORTED 而非误报。"""

    def __init__(self, message: str, origin: Optional[Origin] = None):
        super().__init__("UNSUPPORTED", message, origin)


class MemoryViolationError(SymCheckError):
    """内存安全违规（越界读写、未初始化读取、位宽不匹配）。"""

    def __init__(self, kind: str, message: str, origin: Optional[Origin] = None):
        super().__init__(kind, message, origin)


class ProtocolViolationError(SymCheckError):
    """硬件加速协议状态机违规（未配置即计算、重复配置、漏释放等）。"""

    def __init__(self, kind: str, message: str, origin: Optional[Origin] = None):
        super().__init__(kind, message, origin)
