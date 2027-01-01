from __future__ import annotations

import dataclasses
import enum
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from copy import deepcopy
from operator import methodcaller
from functools import partial, wraps as functools_wraps
from textwrap import dedent
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    NoReturn,
    TypeVar,
    cast,
    final,
    overload,
)
from typing_extensions import Concatenate, ParamSpec, Self
try:
    from functools import Placeholder  # type: ignore
except ImportError:
    _FT_HAS_PLACEHOLDER = False
else:
    _FT_HAS_PLACEHOLDER = True


__all__ = (
    'Transaction',
    'SimpleTransaction',
    'ExecResultDependentTransaction',
)


PS = ParamSpec('PS')
T = TypeVar('T')
Tr = TypeVar('Tr', bound='Transaction')
TBParent = TypeVar(
    'TBParent',
    bound='_TransactionBuilder[Any, Any] | None',
)
Cls = TypeVar('Cls', bound=type)
C_ex_in = TypeVar('C_ex_in')
C_rb_in = TypeVar('C_rb_in')
C_ex_out = TypeVar('C_ex_out', bound=Callable[..., Any] | None)
C_rb_out = TypeVar('C_rb_out', bound=Callable[..., Any] | None)
V = TypeVar('V')

_TR_STATUS_ALLOWED_TRANSITIONS = {
    'CREATED': {'EXECUTED'},
    # An executed transaction is either eventually rolled back or
    # committed; the two outcomes are mutually exclusive, and one cannot
    # transition from one to the other
    'EXECUTED': {'ROLLED_BACK', 'COMMITTED'},
}


@overload
def _fix_doc(
    cls: Cls,
    prepend_chunks: Sequence[str | None] = (),
    append_chunks: Sequence[str | None] = (),
    sep: str = '\n\n',
    strip: bool = True,
) -> Cls:
    ...


@overload
def _fix_doc(
    cls: None = None,
    prepend_chunks: Sequence[str | None] = (),
    append_chunks: Sequence[str | None] = (),
    sep: str = '\n\n',
    strip: bool = True,
) -> Callable[[Cls], Cls]:
    ...


def _fix_doc(
    cls: Cls | None = None,
    prepend_chunks: Sequence[str | None] = (),
    append_chunks: Sequence[str | None] = (),
    sep: str = '\n\n',
    strip: bool = True,
) -> Cls | Callable[[Cls], Cls]:
    if cls is None:
        return partial(
            _fix_doc,
            prepend_chunks=prepend_chunks,
            append_chunks=append_chunks,
            sep=sep,
            strip=strip,
        )

    doc_chunks: list[str] = [
        maybe_chunk
        for maybe_chunk in [
            *(prepend_chunks or []),
            *[getattr(cls, '__doc__', None)],
            *(append_chunks or []),
        ]
        if maybe_chunk is not None
    ]
    if doc_chunks:
        if strip:
            doc_chunks = [dedent(chunk).strip('\n') for chunk in doc_chunks]
        cls.__doc__ = sep.join(doc_chunks)
    return cls


@final
class _TransactionStatus(enum.Enum):
    """
    Representation of the status of a :py:class:`Transaction`.
    """
    CREATED = enum.auto()
    EXECUTED = enum.auto()
    ROLLED_BACK = enum.auto()
    COMMITTED = enum.auto()
    ERROR = enum.auto()

    def _can_become(self, other: Self) -> bool:
        """
        Check whether a status transition is allowed.
        """
        allowed = _TR_STATUS_ALLOWED_TRANSITIONS.get(self.name, set())
        return other.name in allowed


class _TransactionState(Generic[T]):
    status: _TransactionStatus = _TransactionStatus.CREATED
    exec_result: T | None = None


class Transaction(ABC):
    """
    ABC describing a transaction.
    """
    @property
    @abstractmethod
    def name(self) -> str | None:
        """
        Optional name
        """

    @property
    @abstractmethod
    def status(self) -> _TransactionStatus:
        """
        Status of the transaction denoted by an enum
        (:py:attr:`.CREATED`, :py:attr:`.EXECUTED`,
        :py:attr:`.ROLLED_BACK`, or :py:attr:`.COMMITTED`)
        """

    @property
    @abstractmethod
    def rb_priority(self) -> float:
        """
        Priority in which the :py:attr:`.roll_back` should be conducted;
        a sequence of :py:attr:`.execute`-d transactions should be
        rolled back by:

        - First, prioritizing those with a HIGH value (0 being the
          default);

        - Then, among those of the same :py:attr:`.rb_priority`,
          prioritizing those executed LATER.
        """

    builder: ClassVar[_TransactionBuilder[Any, Any]]

    CREATED: ClassVar[_TransactionStatus] = _TransactionStatus.CREATED
    EXECUTED: ClassVar[_TransactionStatus] = _TransactionStatus.EXECUTED
    ROLLED_BACK: ClassVar[_TransactionStatus] = _TransactionStatus.ROLLED_BACK
    COMMITTED: ClassVar[_TransactionStatus] = _TransactionStatus.COMMITTED
    ERROR: ClassVar[_TransactionStatus] = _TransactionStatus.ERROR

    @abstractmethod
    def execute(self) -> bool:
        """
        Return:
            :py:const:`True` if the instance is in an executable state
            (i.e. ``.status=.CREATED``) and there is "something" to be
            executed;
            :py:const:`False` otherwise

        Side effects:
            - Whatever side effect executing said "something" has

            - If said execution succeeds or there is nothing to be
              executed, :py:attr:`.status` incremented to
              :py:attr:`.EXECUTED`

            - If said execution fails, :py:attr:`.status` incremented to
              :py:attr:`.ERROR`
        """

    @abstractmethod
    def roll_back(self) -> bool:
        """
        Return:
            :py:const:`True` if the instance is in an roll-back-able
            state (i.e. ``.status=.EXECUTED``) and there is "something"
            to be rolled back;
            :py:const:`False` otherwise

        Side effects:
            - Whatever side effect rolling back said "something" has

            - If said roll-back succeeds or there is nothing to be
              rolled back, :py:attr:`.status` incremented to
              :py:attr:`.ROLLED_BACK`

            - If said roll-back fails, :py:attr:`.status` incremented to
              :py:attr:`.ERROR`
        """

    @abstractmethod
    def commit(self) -> bool:
        """
        Return:
            :py:const:`True` if the instance is in an commit-able
            state (i.e. ``.status=.EXECUTED``);
            :py:const:`False` otherwise

        Side effects:
            If ``.status=.EXECUTED``, it is incremented to
            :py:attr:`.COMMITTED`
        """

    def copy(self, deep: bool = False) -> Self:
        """
        Create and return a fresh new instance, copying over data
        (:py:attr:`.name`, the "somethings" to be executed by
        :py:meth:`.execute` and :py:meth:`.roll_back`, ...) but leaving
        internal states (e.g. :py:attr:`.status`) alone.
        """
        fields = _as_dict_filtered(self, init=bool)
        if deep:
            fields = deepcopy(fields)
        return type(self)(**fields)

    def _build_derivative(self, builder_mthd: str, /, *args, **kwargs) -> Self:
        caller: Callable[
            [_TransactionBuilder[Any, Self]],
            _TransactionBuilder[Any, Self]
        ] = methodcaller(builder_mthd, *args, **kwargs)
        return caller(self.builder.with_base(self)).build()

    def with_name(self, name: str | None) -> Self:
        """
        Create a new instance with the :py:attr:`.name` replaced.

        Example:
            >>> base = (
            ...     SimpleTransaction.builder
            ...     .with_rb(print, 'rollback')
            ...     .with_ex(print, 'execute')
            ...     .build()
            ... )
            >>> new = base.with_name('foo')
            >>> assert base.ex_func == new.ex_func
            >>> assert base.rb_func == new.rb_func
            >>> assert base.rb_priority == new.rb_priority
            >>> assert (base.name, new.name) == (None, 'foo')
        """
        return self._build_derivative('with_name', name)

    def with_priority(self, priority: float) -> Self:
        """
        Create a new instance with the :py:attr:`.rb_priority` replaced.

        Example:
            >>> base = SimpleTransaction(name='foo')
            >>> assert base.rb_priority == 0
            >>> assert (new := base.with_priority(5)).rb_priority == 5
            >>> assert base.ex_func is None is new.ex_func
            >>> assert base.rb_func is None is new.rb_func
            >>> assert base.name == 'foo' == new.name
        """
        return self._build_derivative('with_priority', priority)


@dataclasses.dataclass(frozen=True)
class _CallbackBasedTransaction(Transaction, Generic[T]):
    """
    Attributes:
        ex_func:
            (Forward) Callable to be called to execute a fresh
            transaction (may be absent in some subclasses)
        rb_func:
            (Backward) Callable to be called to roll back an executed
            transaction (may be absent in some subclasses)
        builder:
            Class attribute providing a fluent interface and the
            following methods for constructing an instance:

            - ``.with_ex(ex: Callable[..., Any], /, *args, **kwargs)``:
              Set the :py:attr:`.ex_func` of the instance; see the
              docstring of :py:meth:`.execute` for an example.

            - ``.with_rb(rb, /, *args, **kwargs)``:
              Set the :py:attr:`.rb_func` of the instance; see the
              docstring of :py:meth:`.roll_back` for examples.

            - ``.with_name(name: str)``:
              Set the :py:attr:`.name` of the instance.

            - ``.with_priority(priority: float)``
              Set the :py:attr:`.rb_priority` of the instance.

            - ``.with_base(base: Transaction)``:
              Set the aforementioned fields of the built instance based
              on the provided instance.

            - ``.build()``
              Create and return the :py:class:`Transaction` instance.

            - ``.build_child()``
              Finish building the current :py:class:`Transaction` and
              go back to building its parent; see
              :py:class:`AtomicTransaction` for more info.

    Methods:
        with_ex(), with_rb(), with_name(), with_priority():
            Create another transaction instance with a single change;
            shorthand for
            ``self.builder.with_base(self).<method>(...).build()``.

    See also:
        :py:class:`Transaction`
    """
    ex_func: Callable[..., T] | None
    rb_func: Callable[..., Any] | None
    name: str | None = None
    rb_priority: float = 0

    _state: _TransactionState[T] = dataclasses.field(
        default_factory=_TransactionState,
        hash=False,
        init=False,
    )

    # To be provided by subclasses; see below
    builder: ClassVar[  # ty: ignore[incompatible-mutable-override]
        _CallbackBasedTransactionBuilder[Any, Any, Any, Any, Any, Any]
    ]

    def __repr__(self) -> str:
        status = type(self).__name__
        if self.name is not None:
            status = f'{status} {self.name!r}'
        status = f'{status} ({self.status.name})'
        attrs: dict[str, str] = {}
        if self.ex_func is not None:
            attrs['ex_func'] = repr(self.ex_func)
        if self.rb_func is not None:
            attrs['rb_func'] = repr(self.rb_func)
        if not attrs:
            return f'<{status}>'
        return '<{}: {}>'.format(
            status,
            ', '.join(f'{k}={v}' for k, v in attrs.items()),
        )

    # ------------------------ Core interfaces -------------------------

    def _call_and_update_state(
        self,
        to: _TransactionStatus,
        call: Callable[PS, Any] | None = None,
        /,
        *args: PS.args,
        **kwargs: PS.kwargs
    ) -> bool:
        if not self.status._can_become(to):
            return False
        try:
            if (called := (call is not None)):
                call(*args, **kwargs)
        except Exception:
            self._state.status = _TransactionStatus.ERROR
            raise
        else:
            self._state.status = to
        return called

    def execute(self) -> bool:
        """
        Return:
            True:
                If the transaction (1) has the :py:attr:`.status`
                :py:attr:`.CREATED` (i.e. not yet executed, rolled back,
                or committed), and (2) has a :py:attr:`.ex_func`.
            False:
                If either (1) or (2) above is false.

        Side effects:
            - If (1) and (2) above are true, :py:attr:`.ex_func` (if
              provided) is called.

            - If (1) above is true, :py:attr:`.status` is updated to:

              - :py:attr:`.EXECUTED` if said call succeeds or didn't
                happen;

              - :py:attr:`.ERROR` otherwise.

        Errors:
            BaseException:
                If raised by :py:attr:`.ex_func`.

        Example:
            >>> tr = SimpleTransaction.builder.with_ex(print, 1).build()
            >>> assert tr.status == tr.CREATED
            >>> assert tr.execute() == True
            1

            Executed transactions cannot be re-executed:

            >>> assert tr.status == tr.EXECUTED
            >>> assert tr.execute() == False

            Failing execution:

            >>> from typing import NoReturn
            >>> from pytest import raises

            >>> def throw(E: type[Exception] = Exception) -> NoReturn:
            ...     raise E

            >>> bad = (
            ...     SimpleTransaction.builder
            ...     .with_ex(throw, E=RuntimeError)
            ...     .build()
            ... )
            >>> assert bad.status == tr.CREATED
            >>> with raises(RuntimeError):
            ...     bad.execute()
            >>> assert bad.status == tr.ERROR
        """
        return self._call_and_update_state(
            _TransactionStatus.EXECUTED,
            None if self.ex_func is None else self._execute,
        )

    def roll_back(self) -> bool:
        """
        Return:
            True:
                If the transaction (1) has the :py:attr:`.status`
                :py:attr:`.EXECUTED` (i.e. has already been executed,
                but not rolled back or committed), and (2) has a
                :py:attr:`.rb_func`.
            False:
                If either (1) or (2) above is false.

        Side effects:
            - If (1) and (2) above are true, :py:attr:`.rb_func` (if
              provided) is called.

            - If (1) above is true, :py:attr:`.status` is updated to:

              - :py:attr:`.ROLLED_BACK` if said call succeeds or didn't
                happen;

              - :py:attr:`.ERROR` otherwise.

        Errors:
            BaseException:
                If raised by :py:attr:`.rb_func`.

        Example:
            Simple transaction:

            >>> tr1 = (
            ...     SimpleTransaction.builder
            ...     .with_rb(print, 1)
            ...     .build()
            ... )

            >>> # Cannot roll back without executing
            >>> assert tr1.status == tr1.CREATED
            >>> assert tr1.roll_back() == False

            >>> # No `.ex_func` -> `False` returned
            >>> assert tr1.status == tr1.CREATED
            >>> assert tr1.execute() == False

            >>> assert tr1.status == tr1.EXECUTED
            >>> assert tr1.roll_back() == True
            1
            >>> assert tr1.status == tr1.ROLLED_BACK

            Failed roll-back:

            >>> from typing import NoReturn
            >>> from pytest import raises

            >>> def throw(E: type[Exception] = Exception) -> NoReturn:
            ...     raise E

            >>> bad =(
            ...     SimpleTransaction.builder
            ...     .with_rb(throw, E=RuntimeError)
            ...     .build()
            ... )
            >>> assert bad.status == bad.CREATED
            >>> assert not bad.execute()
            >>> assert bad.status == bad.EXECUTED
            >>> with raises(RuntimeError):
            ...     bad.roll_back()
            >>> assert bad.status == bad.ERROR

            Transaction with a roll-back (backward) function taking the
            return value of the execute (forward) function; note that
            additional positional arguments are passed AFTER said return
            value:

            >>> tr2 = (
            ...     ExecResultDependentTransaction.builder
            ...     .with_ex(str.upper, 'foo')
            ...     .with_rb(print, 'BAR', sep=':')
            ...     .build()
            ... )
            >>> assert tr2.status == tr2.CREATED
            >>> assert tr2.execute() == True
            >>> assert tr2.status == tr2.EXECUTED
            >>> assert tr2.roll_back() == True
            FOO:BAR
            >>> assert tr2.status == tr2.ROLLED_BACK

            Instead of providing a callable to which
            :py:attr:`.ex_func`'s return value should be passed, one can
            also supply a string and call its corresponding method:

            >>> class MyStr(str):
            ...     def print(
            ...         self,
            ...         *,
            ...         repeat: int = 1,
            ...         **kwargs
            ...     ) -> None:
            ...         print(*((str(self),) * repeat), **kwargs)

            >>> tr3 = (
            ...     ExecResultDependentTransaction.builder
            ...     .with_ex(MyStr, 'foo')
            ...     .with_rb('print', repeat=3, sep='! ', end='!')
            ...     .build()
            ... )
            >>> assert tr3.status == tr3.CREATED
            >>> assert tr3.execute() == True
            >>> assert tr3.status == tr3.EXECUTED
            >>> assert tr3.roll_back() == True
            foo! foo! foo!
            >>> assert tr3.status == tr3.ROLLED_BACK

            A rolled-back transaction is "spent"; it can no longer be
            modified:

            >>> for tr in tr1, tr2, tr3:
            ...     assert tr.execute() == False
            ...     assert tr.status == tr.ROLLED_BACK
            ...     assert tr.roll_back() == False
            ...     assert tr.status == tr.ROLLED_BACK
            ...     assert tr.commit() == False
            ...     assert tr.status == tr.ROLLED_BACK
        """
        return self._call_and_update_state(
            _TransactionStatus.ROLLED_BACK,
            None if self.rb_func is None else self._roll_back,
        )

    def commit(self) -> bool:
        """
        Return:
            Whether the transaction has the :py:attr:`.status`
            :py:attr:`.EXECUTED` (i.e. has already been executed, but
            not rolled back or committed).

        Side effects:
            If the call returns :py:const:`True`, :py:attr:`.status` is
            updated to :py:attr:`.COMMITTED`.

        Example:

            >>> tr = SimpleTransaction.builder.with_ex(print, 1).build()

            >>> # Cannot commit without executing
            >>> assert tr.status == tr.CREATED
            >>> assert tr.commit() == False
            >>> assert tr.status == tr.CREATED
            >>> assert tr.execute() == True
            1
            >>> assert tr.status == tr.EXECUTED
            >>> assert tr.commit() == True
            >>> assert tr.status == tr.COMMITTED

            A committed transaction is "spent"; it can no longer be
            modified:

            >>> assert tr.execute() == False
            >>> assert tr.status == tr.COMMITTED
            >>> assert tr.roll_back() == False
            >>> assert tr.status == tr.COMMITTED
            >>> assert tr.commit() == False
            >>> assert tr.status == tr.COMMITTED
        """
        return self._call_and_update_state(
            _TransactionStatus.COMMITTED,
            lambda: None,  # Pass a dummy so there's something to call
        )

    @abstractmethod
    def _execute(self) -> None:
        ...

    @abstractmethod
    def _roll_back(self) -> None:
        ...

    @property
    def status(self) -> _TransactionStatus:
        return self._state.status

    # ---------------------- Construction methods ----------------------

    def copy(self, deep: bool = False) -> Self:
        r"""
        Example:
            >>> from typing import Any

            >>> def get_fields(tr: Transaction) -> dict[str, Any]:
            ...     fields = {
            ...         field: getattr(tr, field)
            ...         for field in ['ex_func', 'rb_func', 'name']
            ...     }
            ...     fields['__class__'] = type(tr)
            ...     return fields

            >>> tr = (
            ...     SimpleTransaction.builder
            ...     .with_ex(print, 1)
            ...     .with_name('foo')
            ...     .build()
            ... )
            >>> assert tr.status == tr.CREATED
            >>> assert tr.execute()
            1
            >>> assert tr.status == tr.EXECUTED

            >>> copy = tr.copy()
            >>> assert (
            ...     (fc := get_fields(copy)) == (ft := get_fields(tr))
            ... ), f'{fc=},\n{ft=}'

            Note that internal states (e.g. :py:attr:`status` and
            private fields) are not copied:

            >>> assert copy.status == copy.CREATED != tr.status
            >>> assert copy.execute()
            1

            Deep copies:

            >>> deep = copy.copy(deep=True)
            >>> assert deep.ex_func is not copy.ex_func
            >>> for field in 'func', 'args', 'keywords':
            ...     assert (
            ...         (vc := getattr(copy.ex_func, field))
            ...         == (vd := getattr(deep.ex_func, field))
            ...     ), f'''\
            ...     copy.ex_func.{field}={vc!r},
            ...     deep.ex_func.{field}={vd!r}\
            ...     '''
        """
        return super().copy(deep=deep)

    @abstractmethod
    def with_ex(self, /, *args, **kwargs) -> Self:
        """
        This base implementation is complete, but subclasses should
        provide wrapper around it with refined signatures and
        docstrings.
        """
        return self._build_derivative('with_ex', *args, **kwargs)

    @abstractmethod
    def with_rb(self, /, *args, **kwargs) -> Self:
        """
        This base implementation is complete, but subclasses should
        provide wrapper around it with refined signatures and
        docstrings.
        """
        return self._build_derivative('with_rb', *args, **kwargs)


@final
@_fix_doc(append_chunks=[_CallbackBasedTransaction.__doc__])
@dataclasses.dataclass(frozen=True, repr=False)
class SimpleTransaction(_CallbackBasedTransaction[Any]):
    """
    Transaction where the :py:attr:`.rb_func` (if provided) can be
    called independent of the return value of :py:attr:`.ex_func`
    (if provided).
    """
    ex_func: Callable[[], Any] | None = None
    rb_func: Callable[[], Any] | None = None

    def _execute(self) -> None:
        if self.ex_func is not None:
            self.ex_func()

    def _roll_back(self) -> None:
        if self.rb_func is not None:
            self.rb_func()

    @overload
    def with_ex(
        self,
        func: Callable[PS, Any],
        /,
        *args: PS.args,
        **kwargs: PS.kwargs
    ) -> Self:
        ...

    @overload
    def with_ex(self, func: None, /) -> Self:
        ...

    def with_ex(
        self,
        func: Callable[..., Any] | None,
        /,
        *args,
        **kwargs
    ) -> Self:
        """
        Create a new instance with the :py:attr:`.ex_func` replaced; if
        additional arguments are supplied, they are
        :py:func:`functools.partial`-ed onto ``func``; if ``func=None``,
        the new instance will not have an :py:attr:`.ex_func`.

        Example:
            >>> base = (
            ...     SimpleTransaction.builder
            ...     .with_ex(print, 'execute')
            ...     .with_rb(print, 'rollback')
            ...     .build()
            ... )
            >>> new = base.with_ex(print, 'EXECUTE')
            >>> assert base.ex_func.args == ('execute',)
            >>> assert new.ex_func.args == ('EXECUTE',)
            >>> assert base.rb_func == new.rb_func
            >>> newer = new.with_ex(None)
            >>> assert newer.ex_func is None
        """
        return super().with_ex(func, *args, **kwargs)

    @overload
    def with_rb(
        self,
        func: Callable[PS, Any],
        /,
        *args: PS.args,
        **kwargs: PS.kwargs
    ) -> Self:
        ...

    @overload
    def with_rb(self, func: None, /) -> Self:
        ...

    def with_rb(
        self,
        func: Callable[..., Any] | None,
        /,
        *args,
        **kwargs
    ) -> Self:
        """
        Create a new instance with the :py:attr:`.rb_func` replaced; if
        additional arguments are supplied, they are
        :py:func:`functools.partial`-ed onto ``func``; if ``func=None``,
        the new instance will not have an :py:attr:`.rb_func`.

        Example:
            >>> base = (
            ...     SimpleTransaction.builder
            ...     .with_ex(print, 'execute')
            ...     .with_rb(print, 'rollback')
            ...     .build()
            ... )
            >>> new = base.with_rb(print, 'ROLLBACK')
            >>> assert base.rb_func.args == ('rollback',)
            >>> assert new.rb_func.args == ('ROLLBACK',)
            >>> assert base.ex_func == new.ex_func
            >>> newer = new.with_rb(None)
            >>> assert newer.rb_func is None
        """
        return super().with_rb(func, *args, **kwargs)


@final
@_fix_doc(append_chunks=[_CallbackBasedTransaction.__doc__])
@dataclasses.dataclass(frozen=True, repr=False)
class ExecResultDependentTransaction(_CallbackBasedTransaction[T]):
    """
    Transaction where the :py:attr:`.rb_func` is to be called with the
    return value of :py:attr:`.ex_func` passed as an argument.
    """
    ex_func: Callable[[], T]
    rb_func: Callable[[T], Any]

    def _execute(self) -> None:
        self._state.exec_result = self.ex_func()

    def _roll_back(self) -> None:
        self.rb_func(cast(T, self._state.exec_result))

    def with_ex(
        self,
        func: Callable[PS, Any],
        /,
        *args: PS.args,
        **kwargs: PS.kwargs
    ) -> Self:
        """
        Create a new instance with the :py:attr:`.ex_func` replaced; if
        additional arguments are supplied, they are
        :py:func:`functools.partial`-ed onto ``func``.

        Example:
            >>> from uuid import uuid4

            >>> base = (
            ...     ExecResultDependentTransaction.builder
            ...     .with_ex(uuid4)
            ...     .with_rb(print, ': rolled back', sep='')
            ...     .build()
            ... )
            >>> new = base.with_ex(lambda: '<transaction>')

            >>> assert base.execute()
            >>> assert base.roll_back()
            ...-...-...-...-...: rolled back
            >>> assert new.execute()
            >>> assert new.roll_back()
            <transaction>: rolled back
        """
        return super().with_ex(func, *args, **kwargs)

    @overload
    def with_rb(
        self,
        func: Callable[PS, Any],
        /,
        *args: PS.args,
        **kwargs: PS.kwargs
    ) -> Self:
        ...

    @overload
    def with_rb(self, func: str, /, *args, **kwargs) -> Self:
        ...

    def with_rb(
        self,
        func: Callable[..., Any] | str,
        /,
        *args,
        **kwargs
    ) -> Self:
        """
        Create a new instance with the :py:attr:`.rb_func` replaced.

        If ``func`` is a callable:

        - If additional arguments are supplied, they are
          :py:func:`functools.partial`-ed onto ``func``.

        - Note that if ``args`` are provided they will be passed to
          ``func`` AFTER the return value of :py:attr:`.ex_func`, which
          is always the first positional argument.

        If ``func`` is a string, :py:func:`operator.methodcaller` is
        used instead to construct :py:attr"`.rb_func`.

        Example:

        >>> from dataclasses import dataclass

        >>> @dataclass
        >>> class Obj:
        ...     x: int
        ...
        ...     def print(self, **kwargs) -> None:
        ...         print(
        ...             f'<{type(self).__name__}: {self.x}>',
        ...             **kwargs,
        ...         )

        >>> base = (
        ...     ExecResultDependentTransaction.builder
        ...     .with_ex(Obj, 1)
        ...     .with_rb(print)
        ...     .build()
        ... )
        >>> with_appended_args = base.with_rb(print, 2, sep=', ')
        >>> with_method_caller = base.with_rb('print')

        >>> assert base.execute()
        >>> assert base.roll_back()
        Obj(x=1)
        >>> assert with_appended_args.execute()
        >>> assert with_appended_args.roll_back()
        Obj(x=1), 2
        >>> assert with_method_caller.execute()
        >>> assert with_method_caller.roll_back()
        <Obj: 1>
        """
        return super().with_rb(func, *args, **kwargs)


@dataclasses.dataclass(frozen=True)
class _TransactionBuilder(ABC, Generic[TBParent, Tr]):
    """
    Helper object for building a :py:class:`Transaction` instance with
    a fluent interface.

    Notes:
        - All fields other than :py:attr:`.owner` are to be considered
        implementation details.

        - The public API (consisting of the instance methods) is
          documented at the docstrings of the :py:attr:`.owner`
          :py:class:`Transaction` subclasses.
    """
    # "Tight" (configurational) attributes
    owner: type[Tr]

    # "Loose" (build-time) attributes
    _name: str | None = dataclasses.field(default=None, repr=False)
    _priority: float = dataclasses.field(default=0, repr=False)
    _parent: TBParent | None = dataclasses.field(default=None, repr=False)

    _builder_fields_to_transaction_fields: ClassVar[dict[str, str]]

    def _replace(self, /, **replacements) -> Self:
        fields = _as_dict_filtered(self)  # No deepcopy, unlike `asdict`
        for field, current in fields.items():
            fields[field] = replacements.get(field, current)
        return type(self)(**fields)

    def with_base(self, base: Tr) -> Self:
        """
        Return:
            New instance with field values taken from the
            :py:class:`Transaction` instance
        """
        fields = {
            bf: getattr(base, tf)
            for bf, tf in self._builder_fields_to_transaction_fields.items()
        }
        return self._replace(**fields)

    def with_name(self, name: str | None) -> Self:
        """
        Return:
            New instance building a transaction with ``.name=name``
        """
        return self._replace(_name=name)

    def with_priority(self, priority: float) -> Self:
        """
        Return:
            New instance building a transaction with
            ``.rb_priority=priority``
        """
        return self._replace(_priority=priority)

    def build_child(self) -> TBParent:
        """
        Return:
            Parent builder instance with an additional child added: the
            resultant transaction of :py:method:`.build`-ing this
            instance.

        Raises:
            RuntimeError:
                If there is no parent builder
        """
        if self._parent is None:
            raise RuntimeError('No parent `Transaction.builder`')
        return self._parent._with_child(self.build())

    @abstractmethod
    def _with_child(self, child: Transaction, /) -> Self:
        """
        Return:
            New instance with ``child.build()`` added as a child

        Notes:
            Whatever "a child" means (or even if it is at all a thing)
            depends on the :py:attr:`.owner` class, and if that isn't
            a :py:class:`NotImplementedError` or :py:class:`TypeError`
            should be raised.
        """

    def build(self) -> Tr:
        """
        Return:
            Transaction instance of :py:attr:`.owner`
        """
        fields: dict[str, Any] = {
            tf: getattr(self, bf)
            for bf, tf in self._builder_fields_to_transaction_fields.items()
        }
        return self.owner(**fields)


@final
@dataclasses.dataclass(frozen=True)
class _CallbackBasedTransactionBuilder(
    _TransactionBuilder[TBParent, Tr],
    Generic[TBParent, Tr, C_ex_in, C_rb_in, C_ex_out, C_rb_out],
):
    # "Tight" (configurational) attributes
    _partial_ex: Callable[Concatenate[C_ex_in, ...], C_ex_out] = cast(
        Any,
        lambda x: x,
    )
    _partial_rb: Callable[Concatenate[C_rb_in, ...], C_rb_out] = cast(
        Any,
        lambda x: x,
    )

    # "Loose" (build-time) attributes
    _ex_func: C_ex_out | None = dataclasses.field(default=None, repr=False)
    _rb_func: C_rb_out | None = dataclasses.field(default=None, repr=False)

    _builder_fields_to_transaction_fields: ClassVar[dict[str, str]] = {
        '_ex_func': 'ex_func',
        '_rb_func': 'rb_func',
        '_name': 'name',
        '_priority': 'rb_priority',
    }

    def _with_child(self, _) -> NoReturn:
        raise NotImplementedError(
            f'{self.owner.__name__} instances have no children',
        )

    def with_ex(self, ex: C_ex_in, /, *args, **kwargs) -> Self:
        return self._replace(_ex_func=self._partial_ex(ex, *args, **kwargs))

    def with_rb(self, rb: C_rb_in, /, *args, **kwargs) -> Self:
        return self._replace(_rb_func=self._partial_rb(rb, *args, **kwargs))


def _maybe_partial(
    func: Callable[PS, T],
    /,
    *args: PS.args,
    **kwargs: PS.kwargs,
) -> Callable[[], T]:
    """
    Example:
        >>> from functools import partial

        >>> assert _maybe_partial(print) is print
        >>> assert (
        ...     func := _maybe_partial(print, 1, 2, sep=', ')
        ... ) is not print
        >>> assert isinstance(func, partial)
        >>> func(3)
        1, 2, 3
    """
    if args or kwargs:
        return partial(func, *args, **kwargs)
    return func


@overload
def _maybe_partial_or_none(
    func: Callable[PS, T],
    /,
    *args: PS.args,
    **kwargs: PS.kwargs,
) -> Callable[[], T]:
    ...


@overload
def _maybe_partial_or_none(func: None, /) -> None:
    ...


def _maybe_partial_or_none(
    func: Callable[PS, T] | None,
    /,
    *args,
    **kwargs,
) -> Callable[[], T] | None:
    if func is None:
        return None
    return _maybe_partial(func, *args, **kwargs)


@overload
def _build_dep_rollback(
    use_placeholder: bool,
    func: Callable[Concatenate[T, PS], V],
    /,
    *args: PS.args,
    **kwargs: PS.kwargs,
) -> Callable[[T], V]:
    ...


@overload
def _build_dep_rollback(
    use_placeholder: Any,
    func: str,
    /,
    *args,
    **kwargs,
) -> Callable[[T], Any]:
    ...


def _build_dep_rollback(
    use_placeholder: Any,
    func: Callable[Concatenate[T, ...], V] | str,
    /,
    *args,
    **kwargs,
) -> Callable[[T], V] | Callable[[T], Any]:
    r"""
    Return:
        If ``func`` is a callable:
            A callable equivalent to
            ``functools.partial(func, functools.Placeholder, \
*args, **kwargs)``;
            that is to say, the creation-time supplied positional
            arguments (if any) are APPENDED to the call-time supplied
            argument for the call. If ``use_placeholder`` is false and
            ``args`` are supplied, an equivalent wrapper function is
            constructed. This is useful for compatibilty with Python <
            3.14.
        If ``func`` is a string:
            A callable calling the named method on the passed argument:
            ``operator.methodcaller(func, *args, **kwargs)``

    Example (``partial``):
        No-op:

        >>> assert _build_dep_rollback(False, print) is print

        Use a wrapper:

        >>> from types import FunctionType

        >>> func = _build_dep_rollback(False, print, 2, 3)
        >>> assert isinstance(func, FunctionType)
        >>> func(1)
        1 2 3
        >>> func(0, sep=', ')
        0, 2, 3

        Use :py:attr:`functools.Placeholder` (where available):

        >>> import functools

        >>> if hasattr(functools, 'Placeholder'):  # 3.14+
        ...     from io import StringIO
        ...
        ...     def print_to_str(*a, **k) -> str:
        ...         with StringIO() as sio:
        ...             print(*a, **k, flush=True, file=sio)
        ...             return sio.getvalue()
        ...
        ...     func = _build_dep_rollback(True, print_to_str, 2, 3)
        ...     assert isinstance(func, functools.partial)
        ...     assert func(1) == '1 2 3\n'
        ...     assert func(0, sep=', ') == '0, 2, 3\n'

    Example (``methodcaller``):
        >>> _build_dep_rollback(..., 'upper')('foo')
        'FOO'
        >>> _build_dep_rollback(..., 'split', maxsplit=2)('1 2 3 4 5')
        ['1', '2', '3 4 5']
    """
    if not callable(func):
        return methodcaller(func, *args, **kwargs)

    @functools_wraps(func)
    def wrapper(arg: T, /, **kw) -> V:
        return func(arg, *args, **{**kwargs, **kw})  # type: ignore

    if not (args or kwargs):  # No-op
        return func
    if TYPE_CHECKING or not use_placeholder:
        if args:
            return wrapper
        return partial(func, **kwargs)
    return partial(func, Placeholder, *args, **kwargs)


def _as_dict_filtered(
    obj: Any,
    /,
    **filters: Callable[[Any], bool],
) -> dict[str, Any]:
    """
    Dict conversion for dataclasses, but (1) without
    :py:func:`dataclasses.asdict`'s recursion down into dataclass
    instances and deep copying, and (2) optionally taking filter
    callables for the synonymous :py:class:`dataclasses.Field`
    attributes (NOT the field values on ``obj``; see example below).

    Examples:
        >>> from dataclasses import asdict, dataclass, field
        >>> from operator import not_

        >>> @dataclass(frozen=True)
        ... class Foo:
        ...     x: int

        >>> @dataclass
        ... class Bar:
        ...     x: Foo
        ...     y: list[int]
        ...     z: int = field(init=False)
        ...
        ...     def __post_init__(self) -> None:
        ...         self.z = self.x.x

        >>> b = Bar(Foo(1), [2, 3])
        >>> assert b.z == 1

        >>> deep_dict = asdict(b)
        >>> shallow_dict = _as_dict_filtered(b)
        >>> assert deep_dict['x'] == {'x': 1}
        >>> assert shallow_dict['x'] is b.x
        >>> assert b.y == deep_dict['y'] is not b.y
        >>> assert shallow_dict['y'] is b.y
        >>> assert deep_dict['z'] == shallow_dict['z'] == 1

        Filtering by :py:class:`dataclasses.Field` attributes:

        >>> filtered_dict = _as_dict_filtered(b, init=not_)
        >>> filtered_dict  # Only the non-init field left
        {'z': 1}
    """
    fields: dict[str, Any] = {}
    for field in dataclasses.fields(obj):
        if all(check(getattr(field, attr)) for attr, check in filters.items()):
            fields[field.name] = getattr(obj, field.name)
    return fields


# Init the module fully

SimpleTransaction.builder = _CallbackBasedTransactionBuilder[
    None,
    SimpleTransaction,
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    Callable[[], Any] | None,
    Callable[[], Any] | None,
](
    SimpleTransaction,
    _partial_ex=cast(
        Callable[..., Callable[[], Any] | None],
        _maybe_partial_or_none,
    ),
    _partial_rb=cast(
        Callable[..., Callable[[], Any] | None],
        _maybe_partial_or_none,
    ),
)
ExecResultDependentTransaction.builder = _CallbackBasedTransactionBuilder[
    None,
    ExecResultDependentTransaction[Any],
    Callable[..., Any],
    Callable[..., Any] | str,  # str -> mthd. caller on the return value
    Callable[[], Any],
    Callable[[Any], Any]
](
    ExecResultDependentTransaction,
    _partial_ex=_maybe_partial,
    _partial_rb=partial(cast(Any, _build_dep_rollback), _FT_HAS_PLACEHOLDER),
)
