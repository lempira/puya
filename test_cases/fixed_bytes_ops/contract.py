import typing

from algopy import Bytes, Contract, UInt64, subroutine, uenumerate
from algopy._primitives import FixedBytes


class FixedBytesOps(Contract):
    def approval_program(self) -> bool:
        # Test basic binary operations
        test_binary_ops()

        # Test augmented assignment operations
        test_augmented_assignment()

        # Test unary operations
        test_unary_ops()

        # Test comparison operations
        test_comparison_ops()

        # Test sequence operations
        test_sequence_ops()

        # Test construction and conversion
        test_construction()

        # Test iteration
        test_iteration()

        return True

    def clear_state_program(self) -> bool:
        return True


@subroutine
def test_binary_ops() -> None:
    """Test binary operations: |, &, ^, +"""
    left = FixedBytes[typing.Literal[1]].from_hex("FF")
    right = FixedBytes[typing.Literal[1]].from_hex("0F")

    # Bitwise OR
    result = left | right
    assert result == FixedBytes[typing.Literal[1]].from_hex("FF")

    # Reverse bitwise OR
    result = right | left
    assert result == FixedBytes[typing.Literal[1]].from_hex("FF")

    # Bitwise XOR
    result = left ^ right
    assert result == FixedBytes[typing.Literal[1]].from_hex("F0")

    # Reverse bitwise XOR
    result = right ^ left
    assert result == FixedBytes[typing.Literal[1]].from_hex("F0")

    # Bitwise AND
    result = left & right
    assert result == FixedBytes[typing.Literal[1]].from_hex("0F")

    # Reverse bitwise AND
    result = right & left
    assert result == FixedBytes[typing.Literal[1]].from_hex("0F")

    # Concatenation (returns Bytes)
    concat_result = left + right
    assert concat_result == Bytes.from_hex("FF0F")

    # Reverse concatenation
    concat_result = right + left
    assert concat_result == Bytes.from_hex("0FFF")

    # Mixed operations with Bytes
    mixed_result = left | Bytes.from_hex("0F")
    assert mixed_result == Bytes.from_hex("FF")


@subroutine
def test_augmented_assignment() -> None:
    """Test augmented assignment operations: |=, &=, ^=, +="""
    # Test |=
    val1 = FixedBytes[typing.Literal[1]].from_hex("F0")
    val1 |= FixedBytes[typing.Literal[1]].from_hex("0F")
    assert val1 == Bytes.from_hex("FF")

    # Test &=
    val2 = FixedBytes[typing.Literal[1]].from_hex("FF")
    val2 &= FixedBytes[typing.Literal[1]].from_hex("0F")
    assert val2 == Bytes.from_hex("0F")

    # Test ^=
    val3 = FixedBytes[typing.Literal[1]].from_hex("FF")
    val3 ^= FixedBytes[typing.Literal[1]].from_hex("0F")
    assert val3 == Bytes.from_hex("F0")


@subroutine
def test_unary_ops() -> None:
    """Test unary operations: ~, bool"""
    val = FixedBytes[typing.Literal[1]].from_hex("FF")

    # Bitwise invert
    inverted = ~val
    assert inverted == FixedBytes[typing.Literal[1]].from_hex("00")

    val2 = FixedBytes[typing.Literal[1]].from_hex("0F")
    inverted2 = ~val2
    assert inverted2 == FixedBytes[typing.Literal[1]].from_hex("F0")

    # Boolean evaluation (non-empty is True)
    if val:
        pass  # This should execute
    else:
        assert False, "Non-zero FixedBytes should be truthy"


@subroutine
def test_comparison_ops() -> None:
    """Test comparison operations: ==, !="""
    val1 = FixedBytes[typing.Literal[2]].from_hex("ABCD")
    val2 = FixedBytes[typing.Literal[2]].from_hex("ABCD")
    val3 = FixedBytes[typing.Literal[2]].from_hex("1234")

    # Equality
    assert val1 == val2
    assert val1 == Bytes.from_hex("ABCD")
    assert val1 == b"\xab\xcd"

    # Inequality
    assert val1 != val3
    assert val1 != Bytes.from_hex("1234")
    assert val1 != b"\x12\x34"


@subroutine
def test_sequence_ops() -> None:
    """Test sequence operations: indexing, slicing, iteration, contains, length"""
    val = FixedBytes[typing.Literal[4]].from_hex("ABCD1234")

    # Length property
    assert val.length == UInt64(4)

    # Indexing (returns Bytes)
    first_byte = val[0]
    assert first_byte == Bytes.from_hex("AB")

    last_byte = val[3]
    assert last_byte == Bytes.from_hex("34")

    # Slicing (returns Bytes)
    slice_result = val[1:3]
    assert slice_result == Bytes.from_hex("CD12")

    slice_result = val[:2]
    assert slice_result == Bytes.from_hex("ABCD")

    slice_result = val[2:]
    assert slice_result == Bytes.from_hex("1234")

    # Iteration
    count = UInt64(0)
    for _byte in val:
        count += 1
    assert count == 4

    # Reverse iteration
    count = UInt64(0)
    for _byte in reversed(val):
        count += 1
    assert count == 4

    # Contains (substring check) with Bytes
    assert Bytes.from_hex("CD12") in val
    assert Bytes.from_hex("FFFF") not in val

    # Contains with FixedBytes
    assert FixedBytes[typing.Literal[2]].from_hex("CD12") in val
    assert FixedBytes[typing.Literal[2]].from_hex("FFFF") not in val


@subroutine
def test_construction() -> None:
    """Test construction and conversion methods"""
    # from_hex
    hex_val = FixedBytes[typing.Literal[2]].from_hex("ABCD")
    assert hex_val == b"\xab\xcd"

    # from_base64
    base64_val = FixedBytes[typing.Literal[2]].from_base64("q80=")  # "ABCD" in base64
    assert base64_val == b"\xab\xcd"

    # from_base32
    base32_val = FixedBytes[typing.Literal[2]].from_base32("VPGQ====")  # "ABCD" in base32
    assert base32_val == b"\xab\xcd"

    # Direct initialization
    direct_val = FixedBytes[typing.Literal[2]](b"\xab\xcd")
    assert direct_val == Bytes(b"\xab\xcd")

    # .bytes property (from BytesBacked)
    bytes_val = hex_val.bytes
    assert bytes_val == Bytes.from_hex("ABCD")

    # from_bytes class method (from BytesBacked)
    from_bytes_val = FixedBytes[typing.Literal[2]].from_bytes(Bytes.from_hex("ABCD"))
    assert from_bytes_val == b"\xab\xcd"


@subroutine
def test_iteration() -> None:
    # from_hex
    val = FixedBytes[typing.Literal[3]].from_hex("ABCDEF")

    for idx, byte in uenumerate(val):
        assert byte == val[idx]
        assert FixedBytes[typing.Literal[1]](byte) == val[idx]

        assert byte in val
        assert FixedBytes[typing.Literal[1]](byte) in val
