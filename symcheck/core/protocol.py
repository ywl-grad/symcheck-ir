"""硬件加速资源协议状态机（3 态：UNINIT -> CONFIGURED -> RELEASED）。"""

from __future__ import annotations
from typing import List, Optional, Tuple

from .errors import Origin, ProtocolViolationError


class ProtocolChecker:
    """检查矩阵加速指令生命周期：必须先 config 再 compute，结束前必须 release。"""

    def __init__(self) -> None:
        self.state: str = "UNINIT"
        self.used: bool = False
        self.last_config_origin: Optional[Origin] = None
        self.history: List[Tuple[str, str, Origin]] = []

    def step(self, action: str, origin: Origin) -> None:
        self.used = True
        prev = self.state
        if action == "config":
            if self.state == "CONFIGURED":
                raise ProtocolViolationError(
                    "DOUBLE_CONFIG",
                    f"重复配置硬件资源（上次配置位于 {self.last_config_origin}，尚未释放）",
                    origin,
                )
            self.state = "CONFIGURED"
            self.last_config_origin = origin
        elif action == "compute":
            if self.state != "CONFIGURED":
                raise ProtocolViolationError(
                    "COMPUTE_WITHOUT_CONFIG",
                    f"在非法状态 {self.state} 下执行矩阵计算（必须先执行 accel.config）",
                    origin,
                )
        elif action == "release":
            if self.state != "CONFIGURED":
                raise ProtocolViolationError(
                    "INVALID_RELEASE",
                    f"在非法状态 {self.state} 下执行资源释放（未配置或重复释放）",
                    origin,
                )
            self.state = "RELEASED"
        else:
            raise ProtocolViolationError("UNKNOWN_ACTION", f"未知协议动作: {action}", origin)
        self.history.append((prev, f"{action}->{self.state}", origin))

    def finalize(self, fallback_origin: Optional[Origin] = None) -> None:
        if self.used and self.state == "CONFIGURED":
            raise ProtocolViolationError(
                "MISSING_RELEASE",
                f"程序结束时硬件资源仍处于 CONFIGURED 状态，缺少 accel.release（配置于 {self.last_config_origin}）",
                self.last_config_origin or fallback_origin,
            )
