import dataclasses
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from itertools import chain
from operator import methodcaller
from textwrap import indent
from traceback import format_exception
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NoReturn,
    TypeVar,
    cast,
    final,
    overload,
)
from typing_extensions import ParamSpec, Self

from ._transactions import (
    _CallbackBasedTransactionBuilder,
    _TransactionBuilder,
    _TransactionStatus,
    ExecResultDependentTransaction,
    SimpleTransaction,
    Transaction,
)

try:
    ExceptionGroup  # ty: ignore[unresolved-reference]
except NameError:  # Python < 3.11
    try:
        from exceptiongroup import ExceptionGroup
    except ImportError:
        _CAN_USE_EX_GROUP = False
    else:
        _CAN_USE_EX_GROUP = True
else:
    _CAN_USE_EX_GROUP = True


__all__ = ('AtomicTransaction',)

TBParent = TypeVar('TBParent', bound=_TransactionBuilder[Any, Any] | None)
AT = TypeVar('AT', bound='AtomicTransaction')
Tr = TypeVar('Tr', bound=Transaction)
PS = ParamSpec('PS')
T = TypeVar('T')


@dataclasses.dataclass
class _AtomicTransactionState:
    status: _TransactionStatus = _TransactionStatus.CREATED
    stacks: defaultdict[float, list[Transaction]] = dataclasses.field(
        default_factory=partial(defaultdict, list),
        hash=False,
        init=False,
    )


@final
@dataclasses.dataclass(frozen=True)
class _AtomicTransactionBuilder(_TransactionBuilder[TBParent, AT]):
    owner: type[AT]
    _children: list[Transaction] = dataclasses.field(
        default_factory=list,
        repr=False,
    )
    _builder_fields_to_transaction_fields: ClassVar[dict[str, str]] = {
        '_children': 'children',
        '_name': 'name',
        '_priority': 'rb_priority',
    }

    def with_children(
        self,
        children: Sequence[Transaction] | Transaction,
    ) -> Self:
        if not isinstance(children, Sequence):
            children = [children]
        return self._replace(_children=children)

    @overload
    def add_child(
        self,
        cls: Literal['simple'],
    ) -> _CallbackBasedTransactionBuilder[
        Self,
        SimpleTransaction,
        Any,
        Any,
        Any,
        Any
    ]:
        ...

    @overload
    def add_child(
        self,
        cls: Literal['dependent'],
    ) -> _CallbackBasedTransactionBuilder[
        Self,
        ExecResultDependentTransaction[Any],
        Any,
        Any,
        Any,
        Any
    ]:
        ...

    @overload
    def add_child(
        self,
        cls: Literal['atomic'],
    ) -> _CallbackBasedTransactionBuilder[
        Self,
        'AtomicTransaction',
        Any,
        Any,
        Any,
        Any
    ]:
        ...

    @overload
    def add_child(
        self,
        cls: type[Tr],
    ) -> _TransactionBuilder[Self, Tr]:
        ...

    def add_child(
        self,
        cls: type[Tr] | Literal['simple', 'dependent', 'atomic'],
    ) -> _TransactionBuilder[Self, Any]:
        try:
            shorthands: dict[str, type[Transaction]] = {
                'simple': SimpleTransaction,
                'dependent': ExecResultDependentTransaction[Any],
                'atomic': AtomicTransaction,
            }
            Cls = shorthands[cast(str, cls)]
        except KeyError:  # Already a type
            Cls = cast(type[Tr], cls)
        return Cls.builder._replace(_parent=self)

    def _with_child(self, child: Transaction) -> Self:
        return self._replace(_children=[*self._children, child])


@final
@dataclasses.dataclass(frozen=True)
class AtomicTransaction(Transaction):
    """
    Transaction composed of other :py:class:`Transaction`s.

    They are handled "atomically":

    - When :py:meth:`.execute`-ing, the child transactions are executed
      one-by-one, and if any fails we stop and roll back all the
      already-executed transactions in reverse order.

    - When :py:meth:`.roll_back`-ing, the child transactions are rolled
      back one-by-one in this order:

      - From high :py:attr:`Transaction.rb_priority` to low, then

      - In reverse order of execution.

      An earlier child transaction's roll-back failing does not prevent
      other sibling transactions from being rolled back.

    Attributes:
        children:
            Sequence of child transactions; normalized to a
            :py:class:`tuple` of their shallow copies, so that they are
            always fresh (and :py:meth:`Transaction.execute`-able) after
            instantiation
        builder:
            Class attribute providing a fluent interface and the
            following methods for constructing an instance:

            - ``.with_children\
(children: Sequence[Transaction] | Transaction)``:
              Set the :py:attr:`.children` of the instance.

            - ``.with_name(name: str)``:
              Set the :py:attr:`.name` of the instance.

            - ``.with_priority(priority: float)``
              Set the :py:attr:`.rb_priority` of the instance.

            - ``.with_base(base: Transaction)``:
              Set the aforementioned fields of the built instance based
              on the provided instance.

            - ``.add_child(cls: type[Transaction] | str)``
              Descend into a builder for the specified
              :py:class:`Transaction` class; the shorthands "simple",
              "dependent", and "atomic" corresponds to the classes
              :py:class:`SimpleTransaction`,
              :py:class:`ExecResultDependentTransaction`, and
              :py:class:`AtomicTransaction` respectively. When done with
              building the child, call ``.build_child()`` to ascend back
              to the parent builder (see example below).

            - ``.build_child()``
              Finish building the current :py:class:`Transaction`, add
              it to the parent's list of :py:attr:`.children`, and go
              back to building said parent (see example below).

            - ``.build()``
              Create and return the :py:class:`Transaction` instance.

    Methods:
        with_children(), with_name(), with_priority(), add_children():
            Create another transaction instance with a single change.

    Examples:
        Building an instance with :py:attr:`.builder`:

        >>> tr = (
        ...     AtomicTransaction.builder
        ...     # Build the first child: simple callbacks
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 1')
        ...         .with_rb(print, 'rb: 1')
        ...         .build_child()
        ...     # Build the second child: roll-back dependent on
        ...     # execution return value
        ...     .add_child('dependent')
        ...         .with_ex(lambda n: print('ex:', n) or n, 2)
        ...         .with_rb(lambda n: print('rb:', n))
        ...         .build_child()
        ...     # Build the third child (note how nested
        ...     # `AtomicTransaction`s are handled)
        ...     .add_child('atomic')
        ...         .add_child('simple')
        ...             .with_ex(print, 'ex', 3, sep=': ')
        ...             .with_rb(print, 'rb', 3, sep=': ')
        ...             .build_child()
        ...         .add_child('simple')
        ...             .with_ex(print, 'ex', 4, sep=': ')
        ...             .with_rb(print, 'rb', 4, sep=': ')
        ...             .build_child()
        ...         .build_child()
        ...     # Build the overall transaction
        ...     .with_name('foo')
        ...     .build()
        ... )
        >>> tr
        <AtomicTransaction 'foo' (CREATED): 3 children>
        >>> assert isinstance(tr.children[0], SimpleTransaction)
        >>> assert isinstance(tr.children[1], ExecResultDependentTransaction)
        >>> assert isinstance(tr.children[2], AtomicTransaction)
        >>> assert len(tr.children[2].children) == 2

        Basic use:

        >>> assert tr.execute() == True
        ex: 1
        ex: 2
        ex: 3
        ex: 4
        >>> assert all(
        ...     child.status == child.EXECUTED for child in tr.children
        ... )
        >>> assert tr.execute() == False

        >>> assert tr.roll_back() == True
        rb: 4
        rb: 3
        rb: 2
        rb: 1
        >>> assert all(
        ...     child.status == child.ROLLED_BACK
        ...     for child in tr.children
        ... )
        >>> assert not tr.roll_back()

        >>> copy = tr.copy()  # Fresh children to be executed
        >>> assert all(
        ...     child.status == child.CREATED
        ...     for child in copy.children
        ... )
        >>> assert copy.execute() == True
        ex: 1
        ex: 2
        ex: 3
        ex: 4
        >>> assert copy.commit() == True
        >>> assert all(
        ...     child.status == child.COMMITTED
        ...     for child in copy.children
        ... )
        >>> assert copy.roll_back() == False   # Cannot roll back
        >>> assert copy.commit() == False  # Cannot re-commit either

        Empty instances:

        >>> empty = AtomicTransaction()
        >>> assert empty.status == empty.CREATED
        >>> assert empty.execute() == False
        >>> assert empty.status == empty.EXECUTED
        >>> assert empty.roll_back() == False
        >>> assert empty.status == empty.ROLLED_BACK

        >>> empty2 = empty.copy()
        >>> assert empty2.status == empty2.CREATED
        >>> assert empty2.execute() == False
        >>> assert empty2.status == empty2.EXECUTED
        >>> assert empty2.commit() == False
        >>> assert empty2.status == empty2.COMMITTED

        The return values of :py:meth:`.execute`, :py:meth:`.roll_back`,
        and :py:meth:`.commit` are dependent on those of the
        :py:attr:`.children`:

        >>> nothing_to_exec = (
        ...     AtomicTransaction.builder
        ...     .add_child('simple')
        ...         .with_rb(print, 1)
        ...         .build_child()
        ...     .build()
        ... )
        >>> assert nothing_to_exec.execute() == False
        >>> assert nothing_to_exec.status == nothing_to_exec.EXECUTED
        >>> assert nothing_to_exec.roll_back() == True
        1
        >>> assert nothing_to_exec.status == nothing_to_exec.ROLLED_BACK

        >>> nothing_to_roll_back = (
        ...     AtomicTransaction.builder
        ...     .add_child('simple')
        ...         .with_ex(print, 1)
        ...         .build_child()
        ...     .build()
        ... )
        >>> assert nothing_to_roll_back.execute() == True
        1
        >>> assert (
        ...     nothing_to_roll_back.status
        ...     == nothing_to_roll_back.EXECUTED
        ... )
        >>> assert nothing_to_roll_back.roll_back() == False
        >>> assert (
        ...     nothing_to_roll_back.status
        ...     == nothing_to_roll_back.ROLLED_BACK
        ... )

        >>> copy = nothing_to_exec.copy()
        >>> assert copy.commit() == False
        >>> assert copy.execute() == False
        >>> assert copy.commit() == True

        Priorization of roll-backs:

        >>> prioritized = (
        ...     AtomicTransaction.builder
        ...     # Positive priority -> roll-back ADVANCED
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 1')
        ...         .with_rb(print, 'rb: 1')
        ...         .with_priority(1.)
        ...         .build_child()
        ...     # Default priority (= 0)
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 2')
        ...         .with_rb(print, 'rb: 2')
        ...         .build_child()
        ...     # Negative priority -> roll-back DEFERRED
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 3')
        ...         .with_rb(print, 'rb: 3')
        ...         .with_priority(-10.)
        ...         .build_child()
        ...     # Default priority (= 0)
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 4')
        ...         .with_rb(print, 'rb: 4')
        ...         .build_child()
        ...     .build()
        ... )
        >>> assert prioritized.execute()
        ex: 1
        ex: 2
        ex: 3
        ex: 4
        >>> assert prioritized.roll_back()
        rb: 1
        rb: 4
        rb: 2
        rb: 3

        Partial roll-back on errors during execution:

        >>> from typing import NoReturn
        >>> from pytest import raises

        >>> def throw(
        ...     e: type[Exception] | Exception = Exception,
        ... ) -> NoReturn:
        ...     raise e

        >>> partial_exec = (
        ...     AtomicTransaction.builder
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 1')
        ...         .with_rb(print, 'rb: 1')
        ...         .build_child()
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 2')
        ...         .with_rb(print, 'rb: 2')
        ...         .build_child()
        ...     # This errors out during `.execute()`...
        ...     .add_child('simple')
        ...         .with_ex(throw, RuntimeError)
        ...         .build_child()
        ...     # ... so this one never gets executed
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 4')
        ...         .with_rb(print, 'rb: 4')
        ...         .build_child()
        ...     .build()
        ... )
        >>> with raises(RuntimeError):
        ...     partial_exec.execute()
        ex: 1
        ex: 2
        rb: 2
        rb: 1
        >>> assert partial_exec.status == partial_exec.ERROR
        >>> assert (
        ...     partial_exec.children[0].status
        ...     == partial_exec.ROLLED_BACK
        ... )
        >>> assert (
        ...     partial_exec.children[1].status
        ...     == partial_exec.ROLLED_BACK
        ... )
        >>> assert (
        ...     partial_exec.children[2].status
        ...     == partial_exec.ERROR
        ... )
        >>> assert (
        ...     partial_exec.children[3].status
        ...     == partial_exec.CREATED
        ... )

        Handling of errors during roll-back:

        >>> partial_roll_back = (
        ...     AtomicTransaction.builder
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 1')
        ...         .with_rb(print, 'rb: 1')
        ...         .build_child()
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 2')
        ...         .with_rb(print, 'rb: 2')
        ...         .build_child()
        ...     # This errors out during `.roll_back()`, which however
        ...     # doesn't prevent the above roll-backs
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 3')
        ...         .with_rb(throw, RuntimeError('foo'))
        ...         .build_child()
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 4')
        ...         .with_rb(print, 'rb: 4')
        ...         .build_child()
        ...     .build()
        ... )

        >>> assert partial_roll_back.execute() == True
        ex: 1
        ex: 2
        ex: 3
        ex: 4
        >>> with raises(RuntimeError, match='foo'):
        ...     partial_roll_back.roll_back()
        rb: 4
        rb: 2
        rb: 1
        >>> assert partial_roll_back.status == partial_roll_back.ERROR
        >>> assert (
        ...     partial_roll_back.children[0].status
        ...     == partial_roll_back.ROLLED_BACK
        ... )
        >>> assert (
        ...     partial_roll_back.children[1].status
        ...     == partial_roll_back.ROLLED_BACK
        ... )
        >>> assert (
        ...     partial_roll_back.children[2].status
        ...     == partial_roll_back.ERROR
        ... )
        >>> assert (
        ...     partial_roll_back.children[3].status
        ...     == partial_roll_back.ROLLED_BACK
        ... )

        >>> two_rb_errors = (
        ...     partial_roll_back.builder
        ...     .with_base(partial_roll_back)
        ...     .add_child('simple')
        ...         .with_ex(print, 'ex: 5')
        ...         .with_rb(throw, ValueError('bar'))
        ...         .build_child()
        ...     .build()
        ... )

        >>> assert two_rb_errors.execute() == True
        ex: 1
        ex: 2
        ex: 3
        ex: 4
        ex: 5
        >>> try:
        ...     two_rb_errors.roll_back()
        ... except Exception as e:  # `ExceptionGroup`-like
        ...     match (exs := getattr(e, 'exceptions', None)):
        ...         case [
        ...             ValueError(args=['bar']),
        ...             RuntimeError(args=['foo']),
        ...         ]:
        ...             pass
        ...         case _:
        ...             assert False, f'{exs=!r}'
        ... else:
        ...     assert False, 'did not raise'
        rb: 4
        rb: 2
        rb: 1
        >>> assert two_rb_errors.status == two_rb_errors.ERROR
        >>> assert (
        ...     two_rb_errors.children[0].status
        ...     == two_rb_errors.ROLLED_BACK
        ... )
        >>> assert (
        ...     two_rb_errors.children[1].status
        ...     == two_rb_errors.ROLLED_BACK
        ... )
        >>> assert (
        ...     two_rb_errors.children[2].status
        ...     == two_rb_errors.ERROR
        ... )
        >>> assert (
        ...     two_rb_errors.children[3].status
        ...     == two_rb_errors.ROLLED_BACK
        ... )
        >>> assert (
        ...     two_rb_errors.children[4].status
        ...     == two_rb_errors.ERROR
        ... )

    See also:
        :py:class:`Transaction`
    """
    children: Sequence[Transaction] = ()
    name: str | None = None
    rb_priority: float = 0

    _state: _AtomicTransactionState = dataclasses.field(
        default_factory=_AtomicTransactionState,
        hash=False,
        init=False,
    )

    builder: ClassVar[  # ty: ignore[incompatible-mutable-override]
        _AtomicTransactionBuilder[Any, Any]
    ]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            'children',
            # Make sure that the transactions are fresh
            tuple(tr.copy() for tr in self.children),
        )

    def __repr__(self) -> str:
        status = type(self).__name__
        if self.name is not None:
            status = f'{status} {self.name!r}'
        status = f'{status} ({self.status.name})'
        if (n := len(self.children)) == 1:
            num = '1 child'
        else:
            num = f'{n} children'
        return f'<{status}: {num}>'

    # ------------------------ Core interfaces -------------------------

    def _broadcast_call_to_children(
        self,
        method: str,
        to: _TransactionStatus,
        *,
        children: Iterable[Transaction] | None = None,
        push_to_stack_after_call: bool = False,
        roll_back_on_error: bool = False,
        collect_errors: bool = False,
        result_collator: Callable[[list[bool]], bool] = any,
        check_status: bool = True,
        update_status: bool = True,
    ) -> bool:
        if children is None:
            children = self.children
        caller = methodcaller(method)

        if check_status and not self.status._can_become(to):
            return False

        results: list[bool] = []
        errors: list[Exception] = []
        try:
            for child in children:
                try:
                    results.append(caller(child))
                    if push_to_stack_after_call:
                        self._stacks[child.rb_priority].append(child)
                except Exception as e:
                    if not collect_errors:
                        raise e
                    errors.append(e)
            if errors:
                _raise_collated_errors(errors, f'failure in {self!r}')
        except BaseException:
            self._state.status = _TransactionStatus.ERROR
            if roll_back_on_error:
                self._roll_back_stack(check_status=False, update_status=False)
            raise

        if update_status:
            self._state.status = to
        return result_collator(results)

    def execute(self) -> bool:
        """
        Return:
            :py:const:`True` if the instance is in an executable state
            (i.e. ``.status=CREATED``) and if any of the
            :py:attr:`.children` to be :py:meth:`Transaction.execute`-d
            returns :py:const:`True`;
            :py:const:`False` otherwise

        Side effects:
            - Whatever effects :py:meth:`Transaction.execute`-ing the
              child transactions have

            - If said execution succeeds or there is nothing to be
              executed, :py:attr:`.status` incremented to
              :py:attr:`.EXECUTED`

            - If said execution fails, :py:attr:`.status` incremented to
              :py:attr:`.ERROR`
        """
        return self._broadcast_call_to_children(
            'execute',
            _TransactionStatus.EXECUTED,
            push_to_stack_after_call=True,
            roll_back_on_error=True,
        )

    def roll_back(self) -> bool:
        """
        Return:
            :py:const:`True` if the instance is in a roll-back-able
            state (i.e. ``.status=EXECUTED``) and if any of the
            :py:attr:`.children` to be
            :py:meth:`Transaction.roll_back`-ed returns
            :py:const:`True`;
            :py:const:`False` otherwise

        Side effects:
            - Whatever effects :py:meth:`Transaction.roll_back`-ing the
              child transactions have

            - If said roll-back succeeds or there is nothing to be
              rolled back, :py:attr:`.status` incremented to
              :py:attr:`.ROLLED_BACK`

            - If said roll-back fails, :py:attr:`.status` incremented to
              :py:attr:`.ERROR`
        """
        return self._roll_back_stack(check_status=True, update_status=True)

    def commit(self) -> bool:
        """
        Return:
            :py:const:`True` if the instance is in a commit-able state
            (i.e. ``.status=EXECUTED``) and if any of the
            :py:attr:`.children` to be :py:meth:`commit`-ed returns
            :py:const:`True`;
            :py:const:`False` otherwise

        Side effects:
            If the call returns :py:const:`True`:

            - All child transactions :py:meth:`Transaction.commit`-ed

            - :py:attr:`.status` updated to :py:attr:`.COMMITTED`
        """
        return self._broadcast_call_to_children(
            'commit',
            _TransactionStatus.COMMITTED,
        )

    def _roll_back_stack(
        self,
        check_status: bool,
        update_status: bool,
    ) -> bool:
        # Roll back:
        # - In descending order of `.rb_priority`, then
        # - Then in reverse order of execution
        children = chain.from_iterable(
            reversed(stack)
            for priority, stack in sorted(self._stacks.items(), reverse=True)
        )
        return self._broadcast_call_to_children(
            'roll_back',
            _TransactionStatus.ROLLED_BACK,
            children=children,
            collect_errors=True,
            check_status=check_status,
            update_status=update_status,
        )

    @property
    def status(self) -> _TransactionStatus:
        return self._state.status

    @property
    def _stacks(self) -> defaultdict[float, list[Transaction]]:
        return self._state.stacks

    # ---------------------- Construction methods ----------------------

    def copy(self, deep: bool = False) -> Self:
        """
        Create a (by default shallow) fresh copy; the data fields
        (:py:attr:`.children` and :py:attr:`.name`) are copied while
        internal states (e.g. :py:attr:`.status`) are left alone.

        Notes:
            Even with ``deep=False``, shallow copies of the
            :py:attr:`.children` are still made as a part of
            initalization.
        """
        return super().copy(deep=deep)

    def with_children(
        self,
        children: Sequence[Transaction] | Transaction,
    ) -> Self:
        """
        Create a new instance with the :py:attr:`.children` replaced.
        """
        return self._build_derivative('with_children', children)

    def add_children(
        self,
        children: Sequence[Transaction] | Transaction,
        *,
        append: bool = True,
    ) -> Self:
        """
        Create a new instance appending ``children`` to
        :py:attr:`.children` (i.e. the former are to be executed LATER
        than the latter); if ``append=False``, the new children are
        prepended instead (i.e. the new children are to be executed
        EARLIER than the original ones).

        Example:
            >>> from collections.abc import Callable

            >>> empty = SimpleTransaction()
            >>> nonempty = (
            ...     SimpleTransaction.builder
            ...     .with_ex(print, 'ex')
            ...     .with_rb(print, 'rb')
            ...     .build()
            ... )
            >>> base = AtomicTransaction().add_children(empty)

            >>> match (
            ...     (tr := base.add_children(nonempty, append=True))
            ...     .children
            ... ):
            ...     case [
            ...         # This matches `empty`
            ...         SimpleTransaction(ex_func=None, rb_func=None),
            ...         # And this `nonempty`
            ...         SimpleTransaction(
            ...             ex_func=Callable(),
            ...             rb_func=Callable(),
            ...         ),
            ...     ]:
            ...         pass
            ...     case _:
            ...         assert False, f'mismatch: {tr.children=!r}'

            >>> match (
            ...     (tr := base.add_children([nonempty], append=False))
            ...     .children
            ... ):
            ...     case [
            ...         SimpleTransaction(
            ...             ex_func=Callable(),
            ...             rb_func=Callable(),
            ...         ),
            ...         SimpleTransaction(ex_func=None, rb_func=None),
            ...     ]:
            ...         pass
            ...     case _:
            ...         assert False, f'mismatch: {tr.children=!r}'
        """
        if not isinstance(children, Sequence):
            children = [children]
        if append:
            children = [*self.children, *children]
        else:
            children = [*children, *self.children]
        return self.with_children(children)


class _GroupedException(Exception):
    """
    Budget :py:class:`ExceptionGroup` providing the ``.message`` and
    ``.exceptions`` interfaces, and an approximation of the formatted
    traceback message.
    """
    def __init__(
        self,
        message: str,
        exceptions: Sequence[Exception],
    ) -> None:
        super().__init__(message, exceptions)
        if not exceptions:
            raise ValueError(f'{exceptions=!r} empty')
        self.message = message
        self.exceptions = list(exceptions)

    def __str__(self) -> str:
        header = '{} ({} sub-exception{})'.format(
            self.message,
            (n := len(self.exceptions)),
            '' if n == 1 else 's',
        )
        chunks: list[str] = [header]
        width = 35
        for i, sub in enumerate(self.exceptions, 1):
            chunks.append('+{:-^{}}'.format(f' {i} ', width))
            # Add prefix even to empty lines
            chunks.extend(
                indent(lines, '| ', predicate=lambda _: True).rstrip('\n')
                for lines in format_exception(sub)
            )
        chunks.append('+' + '-' * width)
        return '\n'.join(chunks)


def _raise_collated_errors(
    errors: list[Exception],
    msg: str | None = None,
) -> NoReturn:
    try:
        error, = errors
    except ValueError:  # More than one, group them
        pass
    else:  # Only one, re-raise it without grouping
        raise error

    RaisedGroup: Callable[[str, list[Exception]], Exception]
    if TYPE_CHECKING or not _CAN_USE_EX_GROUP:
        RaisedGroup = _GroupedException
    else:
        RaisedGroup = ExceptionGroup
    raise RaisedGroup(msg or '', errors)


# Init the module
AtomicTransaction.builder = _AtomicTransactionBuilder[None, AtomicTransaction](
    owner=AtomicTransaction,
)
