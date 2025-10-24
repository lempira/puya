import base64
import typing
from collections.abc import Sequence

from puya import algo_constants, log, utils
from puya.awst import wtypes
from puya.awst.nodes import (
    BytesAugmentedAssignment,
    BytesBinaryOperation,
    BytesBinaryOperator,
    BytesConstant,
    BytesEncoding,
    BytesUnaryOperation,
    BytesUnaryOperator,
    CallArg,
    CheckedMaybe,
    Expression,
    IndexExpression,
    IntersectionSliceExpression,
    NumericComparison,
    NumericComparisonExpression,
    PuyaLibCall,
    PuyaLibFunction,
    ReinterpretCast,
    Statement,
    UInt64Constant,
)
from puya.errors import CodeError, InternalError
from puya.parse import SourceLocation
from puyapy import models
from puyapy.awst_build import intrinsic_factory, pytypes
from puyapy.awst_build.eb import _expect as expect
from puyapy.awst_build.eb._base import FunctionBuilder, GenericTypeBuilder
from puyapy.awst_build.eb._bytes_backed import (
    BytesBackedInstanceExpressionBuilder,
    BytesBackedTypeBuilder,
)
from puyapy.awst_build.eb._utils import (
    compare_bytes,
    dummy_statement,
    dummy_value,
    resolve_negative_literal_index,
)
from puyapy.awst_build.eb.bool import BoolExpressionBuilder
from puyapy.awst_build.eb.bytes import BytesExpressionBuilder, BytesTypeBuilder
from puyapy.awst_build.eb.factories import builder_for_instance
from puyapy.awst_build.eb.interface import (
    BuilderBinaryOp,
    BuilderComparisonOp,
    BuilderUnaryOp,
    InstanceBuilder,
    LiteralBuilder,
    NodeBuilder,
)
from puyapy.awst_build.eb.uint64 import UInt64ExpressionBuilder

logger = log.get_logger(__name__)


class FixedBytesGenericTypeBuilder(GenericTypeBuilder):
    """Handles the generic FixedBytes type (before parameterization)."""

    @typing.override
    def call(
        self,
        args: Sequence[NodeBuilder],
        arg_kinds: list[models.ArgKind],
        arg_names: list[str | None],
        location: SourceLocation,
    ) -> InstanceBuilder:
        # Cannot instantiate the generic type directly
        raise CodeError(
            "FixedBytes requires a type parameter, e.g., FixedBytes[Literal[32]]",
            location,
        )


class FixedBytesTypeBuilder(BytesBackedTypeBuilder[pytypes.PyType]):
    """Handles parameterized FixedBytes types like FixedBytes[Literal[32]]."""

    def __init__(self, typ: pytypes.PyType, location: SourceLocation):
        if not isinstance(typ, pytypes.FixedBytesType):
            raise InternalError("FixedBytesTypeBuilder requires a FixedBytesType", location)

        if typ.length < 0:
            raise CodeError("FixedBytes length must be non-negative", location)

        self._length = typ.length

        super().__init__(typ, location)

    @typing.override
    def try_convert_literal(
        self, literal: LiteralBuilder, location: SourceLocation
    ) -> InstanceBuilder | None:
        pytype = self.produces()

        if not isinstance(pytype, pytypes.FixedBytesType):
            raise InternalError("FixedBytesTypeBuilder requires a FixedBytesType", location)

        match literal.value:
            case bytes(literal_value):
                if len(literal_value) != pytype.length:
                    logger.error(
                        f"bytes constant length {len(literal_value)} does not match "
                        f"FixedBytes[{pytype.length}] length",
                        location=literal.source_location,
                    )
                if len(literal_value) > algo_constants.MAX_BYTES_LENGTH:
                    logger.error(
                        "bytes constant exceeds max length", location=literal.source_location
                    )

                expr = BytesConstant(
                    value=literal_value, encoding=BytesEncoding.unknown, source_location=location
                )
                return FixedBytesExpressionBuilder(expr, pytype)
        return None

    @typing.override
    def call(
        self,
        args: Sequence[NodeBuilder],
        arg_kinds: list[models.ArgKind],
        arg_names: list[str | None],
        location: SourceLocation,
    ) -> InstanceBuilder:
        arg = expect.exactly_one_arg_of_type_else_dummy(
            args, pytypes.BytesType, location, resolve_literal=True
        )

        arg_expr = arg.resolve()
        pytype = self.produces()

        fixed_bytes_expr = CheckedMaybe.from_tuple_items(
            expr=ReinterpretCast(
                expr=arg_expr,
                wtype=pytype.checked_wtype(location),
                source_location=location,
            ),
            check=NumericComparisonExpression(
                source_location=location,
                operator=NumericComparison.eq,
                lhs=intrinsic_factory.bytes_len(expr=arg_expr, loc=location),
                rhs=UInt64Constant(value=self._length, source_location=location),
            ),
            source_location=location,
            comment="Length must be {fixedType.length}",
        )
        return FixedBytesExpressionBuilder(fixed_bytes_expr, pytype)

    @typing.override
    def member_access(self, name: str, location: SourceLocation) -> NodeBuilder:
        """Handle type-level member access like FixedBytes[32].from_hex()"""
        pytype = self.produces()
        match name:
            case "from_base32":
                return _FromEncodedStr(location, BytesEncoding.base32, pytype)
            case "from_base64":
                return _FromEncodedStr(location, BytesEncoding.base64, pytype)
            case "from_hex":
                return _FromEncodedStr(location, BytesEncoding.base16, pytype)
            case _:
                return super().member_access(name, location)


class _FromEncodedStr(FunctionBuilder):
    def __init__(
        self,
        location: SourceLocation,
        encoding: typing.Literal[BytesEncoding.base16, BytesEncoding.base32, BytesEncoding.base64],
        pytype: pytypes.PyType,
    ):
        if not isinstance(pytype, pytypes.FixedBytesType):
            raise InternalError("FixedBytesTypeBuilder requires a FixedBytesType", location)

        super().__init__(location=location)
        self.encoding = encoding
        self.result_pytype = pytype

    @typing.override
    def call(
        self,
        args: Sequence[NodeBuilder],
        arg_kinds: list[models.ArgKind],
        arg_names: list[str | None],
        location: SourceLocation,
    ) -> InstanceBuilder:
        arg = expect.exactly_one_arg(args, location, default=expect.default_none)
        if arg is not None:
            encoded_value = expect.simple_string_literal(arg, default=expect.default_none)
            if encoded_value is not None:
                match self.encoding:
                    case BytesEncoding.base64:
                        if not utils.valid_base64(encoded_value):
                            logger.error("invalid base64 value", location=arg.source_location)
                            bytes_value = b""
                        else:
                            bytes_value = base64.b64decode(encoded_value)
                    case BytesEncoding.base32:
                        if not utils.valid_base32(encoded_value):
                            logger.error("invalid base32 value", location=arg.source_location)
                            bytes_value = b""
                        else:
                            bytes_value = base64.b32decode(encoded_value)
                    case BytesEncoding.base16:
                        encoded_value = encoded_value.upper()
                        if not utils.valid_base16(encoded_value):
                            logger.error("invalid base16 value", location=arg.source_location)
                            bytes_value = b""
                        else:
                            bytes_value = base64.b16decode(encoded_value)
                    case _:
                        typing.assert_never(self.encoding)

                # Validate length matches the FixedBytes type
                if len(bytes_value) != self.result_pytype.length:
                    logger.error(
                        f"decoded bytes length {len(bytes_value)} does not match "
                        f"FixedBytes[{self.result_pytype.length}] length",
                        location=arg.source_location,
                    )

                expr = BytesConstant(
                    source_location=location,
                    value=bytes_value,
                    encoding=self.encoding,
                    wtype=self.result_pytype.checked_wtype(location),
                )
                return FixedBytesExpressionBuilder(expr, self.result_pytype)
        return dummy_value(self.result_pytype, location)


class FixedBytesExpressionBuilder(BytesBackedInstanceExpressionBuilder[pytypes.FixedBytesType]):
    """Handles runtime operations on FixedBytes instances."""

    def __init__(self, expr: Expression, pytype: pytypes.PyType):
        if not isinstance(pytype, pytypes.FixedBytesType):
            raise InternalError(
                "FixedBytesExpressionBuilder requires a FixedBytesType", expr.source_location
            )

        super().__init__(pytype, expr)

    def length(self, location: SourceLocation) -> InstanceBuilder:
        len_call = intrinsic_factory.bytes_len(expr=self.resolve(), loc=location)
        return UInt64ExpressionBuilder(len_call)

    @typing.override
    def member_access(self, name: str, location: SourceLocation) -> NodeBuilder:
        match name:
            case "length":
                return self.length(location)
            case _:
                # Delegate to BytesBackedInstanceExpressionBuilder for .bytes property
                return super().member_access(name, location)

    @typing.override
    def index(self, index: InstanceBuilder, location: SourceLocation) -> InstanceBuilder:
        length = self.length(location)
        index = resolve_negative_literal_index(index, length, location)
        expr = IndexExpression(
            base=self.resolve(),
            index=index.resolve(),
            wtype=wtypes.bytes_wtype,
            source_location=location,
        )
        # Indexing returns a single byte as Bytes type
        return BytesExpressionBuilder(expr)

    @typing.override
    def slice_index(
        self,
        begin_index: InstanceBuilder | None,
        end_index: InstanceBuilder | None,
        stride: InstanceBuilder | None,
        location: SourceLocation,
    ) -> InstanceBuilder:
        if stride is not None:
            logger.error("stride is not supported", location=stride.source_location)

        slice_expr: Expression = IntersectionSliceExpression(
            base=self.resolve(),
            begin_index=_eval_slice_component(begin_index),
            end_index=_eval_slice_component(end_index),
            wtype=wtypes.bytes_wtype,
            source_location=location,
        )
        # Slicing returns Bytes type (not FixedBytes since length may change)
        return BytesExpressionBuilder(slice_expr)

    @typing.override
    def iterate(self) -> Expression:
        return self.resolve()

    @typing.override
    def iterable_item_type(self) -> pytypes.PyType:
        return pytypes.BytesType

    @typing.override
    def bool_eval(self, location: SourceLocation, *, negate: bool = False) -> InstanceBuilder:
        len_expr = intrinsic_factory.bytes_len(self.resolve(), location)
        len_builder = UInt64ExpressionBuilder(len_expr)
        return len_builder.bool_eval(location, negate=negate)

    @typing.override
    def unary_op(self, op: BuilderUnaryOp, location: SourceLocation) -> InstanceBuilder:
        if op == BuilderUnaryOp.bit_invert:
            return FixedBytesExpressionBuilder(
                BytesUnaryOperation(
                    expr=self.resolve(),
                    op=BytesUnaryOperator.bit_invert,
                    source_location=location,
                ),
                self.pytype,
            )
        return super().unary_op(op, location)

    @typing.override
    def contains(self, item: InstanceBuilder, location: SourceLocation) -> InstanceBuilder:
        # Accept either BytesType or FixedBytesType
        if isinstance(item.pytype, pytypes.FixedBytesType):
            item = item.resolve_literal(
                converter=FixedBytesTypeBuilder(item.pytype, item.source_location)
            )
            if not isinstance(item, FixedBytesExpressionBuilder):
                raise InternalError(
                    "Expected FixedBytesExpressionBuilder after literal conversion",
                    item.source_location,
                )
            item_expr = item.bytes(location).resolve()
        else:
            item_expr = expect.argument_of_type_else_dummy(
                item, pytypes.BytesType, resolve_literal=True
            ).resolve()
        is_substring_expr = PuyaLibCall(
            func=PuyaLibFunction.is_substring,
            args=[CallArg(value=item_expr, name=None), CallArg(value=self.resolve(), name=None)],
            source_location=location,
        )
        return BoolExpressionBuilder(is_substring_expr)

    @typing.override
    def compare(
        self, other: InstanceBuilder, op: BuilderComparisonOp, location: SourceLocation
    ) -> InstanceBuilder:
        # Allow comparison with both Bytes and FixedBytes
        if isinstance(other.pytype, pytypes.FixedBytesType):
            other = other.resolve_literal(
                converter=FixedBytesTypeBuilder(other.pytype, other.source_location)
            )
            if not isinstance(other, FixedBytesExpressionBuilder):
                raise InternalError(
                    "Expected FixedBytesExpressionBuilder after literal conversion",
                    other.source_location,
                )
            other = other.bytes(location)
        else:
            other = other.resolve_literal(converter=BytesTypeBuilder(other.source_location))
        return compare_bytes(
            self=self.bytes(location), op=op, other=other, source_location=location
        )

    @typing.override
    def binary_op(
        self,
        other: InstanceBuilder,
        op: BuilderBinaryOp,
        location: SourceLocation,
        *,
        reverse: bool,
    ) -> InstanceBuilder:
        bytes_op = _translate_binary_bytes_operator(op)
        if bytes_op is None:
            return NotImplemented  # type: ignore[no-any-return]

        # Allow binary operations with both Bytes and FixedBytes
        if isinstance(other.pytype, pytypes.FixedBytesType):
            other = other.resolve_literal(
                converter=FixedBytesTypeBuilder(other.pytype, other.source_location)
            )
        else:
            other = other.resolve_literal(converter=BytesTypeBuilder(other.source_location))

        if not (
            pytypes.BytesType <= other.pytype or isinstance(other.pytype, pytypes.FixedBytesType)
        ):
            return NotImplemented  # type: ignore[no-any-return]

        lhs: InstanceBuilder = self
        rhs: InstanceBuilder = other

        # Maintain fixed length type if both operands match and operation is not concatenation
        expr_type = (
            lhs.pytype
            if bytes_op != BytesBinaryOperator.add and lhs.pytype == rhs.pytype
            else pytypes.BytesType
        )

        if reverse:
            (lhs, rhs) = (rhs, lhs)
        bin_op_expr = BytesBinaryOperation(
            source_location=location,
            left=lhs.resolve(),
            right=rhs.resolve(),
            op=bytes_op,
            wtype=expr_type.checked_wtype(location),
        )

        return builder_for_instance(expr_type, bin_op_expr)

    @typing.override
    def augmented_assignment(
        self, op: BuilderBinaryOp, rhs: InstanceBuilder, location: SourceLocation
    ) -> Statement:
        bytes_op = _translate_binary_bytes_operator(op)
        if bytes_op is None:
            logger.error(f"unsupported operator for type: {op.value!r}", location=location)
            return dummy_statement(location)

        # Accept both Bytes and FixedBytes for augmented assignment
        if isinstance(rhs.pytype, pytypes.FixedBytesType):
            rhs = expect.argument_of_type_else_dummy(rhs, rhs.pytype, resolve_literal=True)
        else:
            rhs = expect.argument_of_type_else_dummy(rhs, pytypes.BytesType, resolve_literal=True)

        target = self.resolve_lvalue()
        return BytesAugmentedAssignment(
            target=target,
            op=bytes_op,
            value=rhs.resolve(),
            source_location=location,
        )


def _translate_binary_bytes_operator(operator: BuilderBinaryOp) -> BytesBinaryOperator | None:
    try:
        return BytesBinaryOperator(operator.value)
    except ValueError:
        return None


def _eval_slice_component(val: NodeBuilder | None) -> Expression | None | int:
    match val:
        case None:
            return None
        case LiteralBuilder(value=int(int_value)):
            return int_value
    return expect.argument_of_type_else_dummy(val, pytypes.UInt64Type).resolve()
