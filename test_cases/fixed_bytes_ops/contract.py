import typing

from algopy import Bytes, Contract, subroutine
from algopy._primitives import FixedBytes


class FixedBytesBinaryOps(Contract):
    def approval_program(self) -> bool:
        do_some_ops(
            left=FixedBytes[typing.Literal[1]].from_hex("FF"),
            right=FixedBytes[typing.Literal[1]].from_hex("0F"),
            concat=Bytes.from_hex("FF0F"),
            bitwise_or=FixedBytes[typing.Literal[1]].from_hex("FF"),
            bitwise_xor=FixedBytes[typing.Literal[1]].from_hex("F0"),
            bitwise_and=FixedBytes[typing.Literal[1]].from_hex("0F"),
        )
        return True

    def clear_state_program(self) -> bool:
        return True


@subroutine
def do_some_ops(
    *,
    left: FixedBytes[typing.Literal[1]],
    right: FixedBytes[typing.Literal[1]],
    concat: Bytes,
    bitwise_or: FixedBytes[typing.Literal[1]],
    bitwise_xor: FixedBytes[typing.Literal[1]],
    bitwise_and: FixedBytes[typing.Literal[1]],
) -> None:
    concat_result = left + right
    assert concat_result == concat

    result = left | right
    assert result == bitwise_or
    result = left ^ right
    assert result == bitwise_xor
    result = left & right
    assert result == bitwise_and
