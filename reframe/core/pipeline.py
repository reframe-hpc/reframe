# Copyright 2016-2024 Swiss National Supercomputing Centre (CSCS/ETH Zurich)
# ReFrame Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: BSD-3-Clause

#
# Basic functionality for regression tests
#

__all__ = [
    'CompileOnlyRegressionTest',
    'RegressionMixin',
    'RegressionTest',
    'RegressionTestDict',
    'RegressionTestDictType',
    'RegressionTestPlugin',
    'RunOnlyRegressionTest'
]


import glob
import hashlib
import functools
import itertools
import inspect
import numbers
import os
import re
import shutil
import yaml
from collections import UserDict
from pathlib import Path

import reframe.core.runtime as rt
import reframe.core.fields as fields
import reframe.utility as util
import reframe.utility.jsonext as jsonext
import reframe.utility.osext as osext
import reframe.utility.sanity as sn
import reframe.utility.typecheck as typ
import reframe.utility.udeps as udeps
from reframe.core.backends import getlauncher, getscheduler
from reframe.core.builtins import (deferrable, deprecate,
                                   loggable, loggable_as, final,
                                   variable, _XFailReference, xfail)
from reframe.core.buildsystems import BuildSystemField
from reframe.core.containers import ContainerPlatform
from reframe.core.fields import remove_convertible
from reframe.core.deferrable import (_DeferredExpression,
                                     _DeferredPerformanceExpression)
from reframe.core.environments import Environment
from reframe.core.exceptions import (BuildError, DependencyError,
                                     PerformanceError, PipelineError,
                                     SanityError, SkipTestError,
                                     ExpectedFailureError,
                                     UnexpectedSuccessError,
                                     ReferenceParseError,
                                     ReframeError)
from reframe.core.hooks import attach_hooks
from reframe.core.logging import getlogger
from reframe.core.meta import RegressionTestMeta
from reframe.core.schedulers import Job
from reframe.core.warnings import user_deprecation_warning
from reframe.utility import ScopedDict


class _NoRuntime(ContainerPlatform):
    '''Proxy container runtime for storing container platform info early
    enough.

    This will be replaced by the framework with a concrete implementation
    based on the current partition info.
    '''

    def emit_prepare_commands(self, stagedir):
        raise NotImplementedError

    def launch_command(self, stagedir):
        raise NotImplementedError


# Meta-type to use for type checking in some variables
Deferrable = typ.make_meta_type('Deferrable', _DeferredExpression)
XfailRef = typ.make_meta_type('XfailRef', _XFailReference)


# Valid systems/environments mini-language
_N = r'(\w[-.+\w]*)'        # name
_NW = rf'(\*|{_N})'         # name or wildcard
_F = rf'([+-]{_N})'         # feature
_OP = r'([=<>]|!=|>=|<=)'   # relational operator (unused for the moment)
_KV = rf'(%{_N}=\S+)'       # key/value pair
_FKV = rf'({_F}|{_KV})'     # feature | key/value pair
_VALID_ENV_SYNTAX = rf'^({_NW}|{_FKV}(\s+{_FKV})*)$'

_S = rf'({_NW}(:{_NW})?)'   # system/partition
_SE = rf'({_N}(:{_N})?)'    # system/partition (exact match; no wildcards)

# Valid syntax variants
#
# _SV1: system/partition combinations w/ wildcards
# _SV2: features and extras only
# _SV3: exact system/partition w/ features and extras
_SV1 = rf'{_S}'
_SV2 = rf'{_FKV}(\s+{_FKV})*'
_SV3 = rf'({_FKV}\s+)*{_SE}(\s+{_FKV})*'
_VALID_SYS_SYNTAX = rf'^({_SV1}|{_SV2}|{_SV3})$'


_PIPELINE_STAGES = (
    '__init__',
    'setup',
    'compile', 'compile_wait',
    'run', 'run_wait',
    'sanity',
    'performance',
    'cleanup'
)


_USER_PIPELINE_STAGES = (
    'init', 'setup', 'compile', 'run', 'sanity', 'performance', 'cleanup'
)


_RFM_TEST_KIND_MIXIN = 0
_RFM_TEST_KIND_COMPILE = 1
_RFM_TEST_KIND_RUN = 2


class RegressionTestPlugin(metaclass=RegressionTestMeta):
    '''A reusable test plugin.

    This is a non-test base class that other tests can inherit from in order
    to augment their behaviour. A plugin can define variables, parameters,
    hooks etc. The following example shows a plugin that defines a variable
    and adds a specific job option for every test that uses it.

    .. code-block:: python

        class MyPlugin(RegressionTestPlugin):
            foo = variable(int, value=0)

            @run_before('run', always_last=True)
            def add_foo_opt(self):
                if self.foo:
                    self.job.options = [f'--foo={self.foo}']


        @simple_test
        class MyTestA(RegressionTest, MyPlugin):
            """A test using the plugin"""

        @simple_test
        class MyTestB(RegressionTest, MyPlugin):
            """Another test using the plugin"""


    This class is equivalent to the deprecated :class:`RegressionMixin`.

    .. versionadded:: 4.9
    '''
    _rfm_regression_class_kind = _RFM_TEST_KIND_MIXIN


class RegressionMixin(RegressionTestPlugin):
    '''Base mixin class for regression tests.

    Multiple inheritance from more than one :class:`RegressionTest` class is
    not allowed. Hence, mixin classes provide the flexibility to bundle
    reusable test add-ons, leveraging the metaclass magic implemented in
    :class:`RegressionTestMeta`. Using this metaclass allows mixin classes to
    use powerful ReFrame features, such as hooks, parameters or variables.

    .. versionadded:: 3.4.2

    .. deprecated:: 4.9

        Use :class:`RegressionTestPlugin` instead.
    '''

    @classmethod
    def __init_subclass__(cls):
        super().__init_subclass__()
        user_deprecation_warning(
            '`RegressionMixin` is deprecated; '
            'please inherit from `RegressionTestPlugin` instead'
        )


class _KeyMatchingDict(UserDict):
    '''Dictionary for matching missing keys to existing ones.

    When a key is missing, it will be tried to matched against all other keys
    in the dictionary, by treating those as regular expressions.

    If a match is not found the ``default_factory`` callable will be called by
    passing the missing key as its sole argument.
    '''
    def __init__(self, default_factory=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._default_factory = default_factory

    def __missing__(self, key):
        # If an exact key match is not found, treat existing keys as regexes
        # and try to match the key
        for k, v in self.data.items():
            if (isinstance(k, str) and isinstance(key, str) and
                re.match(f'^{k}$', key)):
                return v

        # If no other key matches, delegate to user callback
        if self._default_factory:
            return self._default_factory(key)

        raise KeyError(key)


class RegressionTestDict(UserDict):
    '''A multi-level dictionary indexed on test attributes.

    This is a dictionary with an arbitrary number of levels. Each level's keys
    are a subset of the possible values that a test's attribute can take. At
    the top-level there must be a special key ``$index``, which determines the
    test attributes that correspond to each dictionary level. If the
    ``$index`` special key is not present, the dictionary behaves as a normal
    dictionary. Here is an example:

    .. code-block:: python

        xdict = RegressionTestDict({
            '$index': ('num_tasks', 'myparam'),
            8: {
                'foo': 'xyz',
                'bar': 'xxx'
            },
            16: {
                'foo': 'abc',
                'bar': 'aaa'
            }
        })

    The ``$index`` special key is consumed upon the dictionary's construction
    and it can later be retrieved explicitly through the :attr:`index`
    property. Any other key is retained as-is, including keys starting with a
    ``$``; subclasses may reserve additional special keys.

    The dictionary can be queried as any other Python dictionary,
    e.g., ``xdict[16]["bar"]`` will give "aaa". However, if keyed with a test,
    it will determine the values of every level based on indexed test
    attributes. For example,

    .. code-block:: python

        xdict[test]

    is roughly equivalent to

    .. code-block:: python

        xdict[test.num_tasks][test.myparam]

    If the test does not have the requested attribute or its value is not in
    the multilevel dictionary, a :py:class:`KeyError` will be raised.

    The ``$index`` of the dictionary can contain the following special
    attributes which will access information about the current system and
    environment of the test:

    - ``$system``: equivalent to ``self.current_system.name``
    - ``$partition``: equivalent to ``self.current_partition.fullname``
    - ``$environ``: equivalent to ``self.current_environ.name``
    - ``$processor.<attr>``: equivalent to a
      ``self.current_partition.processor.<attr>``
    - ``$dev.<devtype>.<attr>``: equivalent to
      ``self.current_partition.select_devices(<devtype>)[0].<attr>``

    Missing index keys
    ------------------

    If a key is missing and is a string, the dictionary will treat the
    keys at that level as anchored regular expressions and
    will match the attribute value against them. The value of the first
    matching key is used. This allows a single entry to act as a fallback
    for many keys (e.g. ``r'foo.*'`` will match all keys starting with
    ``foo``).

    Users can also define a test protocol to handle missing keys instead of
    raising :class:`KeyError`. This is controlled by the ``protocol`` keyword
    argument of the dictionary's constructor. The protocol
    argument s a simple string and once attached, if a key is missing during
    test-based lookup, the following test callback method will be called, if
    defined:

    .. code-block:: python

        __<protocol>_missing_<subindex>__(data, key)

    ``data`` is the sub-dictionary at the level of the sub-index and ``key``
    is the missing key. In case the sub-index has one of the special values
    above, every special character will be converted to `_` and then the
    method will be looked up. In the example above, if we constructed the
    dictionary with ``protocol="proto"``, and tried retrieve its value with a
    test with ``num_tasks=32``, the following method would be called to
    retrieve the missing value:

    .. code-block:: python

        test.__proto_missing_num_nodes__(data={
            8: {
                'foo': 'xyz',
                'bar': 'xxx'
            },
            16: {
                'foo': 'abc',
                'bar': 'aaa'
            }
        }, key=32)

    This method should return the missing value or raise :class:`KeyError`.

    Constructor arguments
    ----------------------

    :user_dict: The user dictionary to be converted to a
        :class:`RegressionTestDict`.
    :value_type: The type of the dictionary values.
        If :obj:`None`, the values can be of any type.
    :protocol: The protocol to be used to handle missing keys.

    .. versionadded:: 4.10

    '''
    def __init__(self, user_dict: dict = None,
                 value_type: type = None, protocol: str = None):
        super().__init__(user_dict or {})
        self._index = self.data.pop('$index', None)
        self._protocol = protocol
        self.validate(value_type)

    def validate(self, value_type):
        '''Validate the type of the dictionary.

        :raises TypeError: if the dictionary does not match the expected type
        '''
        value_type = value_type or object
        if self._index is None:
            dict_type = typ.Dict[~Deferrable, value_type]
        else:
            dict_type = value_type
            for _ in self._index:
                dict_type = typ.Dict[~Deferrable, dict_type]

        if not isinstance(self.data, dict_type):
            raise TypeError(f'user dictionary {self.data} '
                            f'does not match type {dict_type}')

    @property
    def protocol(self):
        '''The protocol associated with this dictionary,
        :obj:`None` otherwise'''
        return self._protocol

    @property
    def index(self):
        '''The index associated with this dictionary, :obj:`None` otherwise'''
        return self._index

    def __getitem__(self, key):
        if not isinstance(key, RegressionTestPlugin):
            return super().__getitem__(key)

        if not self._index:
            raise KeyError(key)

        test = key
        try:
            data = self.data
            for subkey in self._index:
                # Attach user's callback for missing keys converting also the
                # special keys
                if subkey.startswith('$'):
                    _subkey  = subkey[1:].replace('.', '_')
                else:
                    _subkey = subkey

                user_default_fn = None
                if self._protocol:
                    resolve_fn = getattr(
                        test, f'__{self._protocol}_missing_{_subkey}__', None
                    )
                    if resolve_fn:
                        user_default_fn = functools.partial(resolve_fn, data)

                data = _KeyMatchingDict(user_default_fn, data)

                subkey_parts = subkey.split('.')
                if subkey_parts == ['$system']:
                    data = data[test.current_system.name]
                elif subkey_parts == ['$partition']:
                    data = data[test.current_partition.fullname]
                elif subkey_parts == ['$environ']:
                    data = data[test.current_environ.name]
                elif (len(subkey_parts) == 2 and
                      subkey_parts[0] == '$processor'):
                    proc = test.current_partition.processor
                    data = data[getattr(proc, subkey_parts[1])]
                elif len(subkey_parts) == 3 and subkey_parts[0] == '$dev':
                    gpus = test.current_partition.select_devices(
                        subkey_parts[1]
                    )[0]
                    data = data[getattr(gpus, subkey_parts[2])]
                else:
                    data = data[getattr(test, subkey)]
        except AttributeError:
            getlogger().warning(f'unknown reference subkey: {subkey}')
            raise KeyError(subkey) from None
        else:
            # If all good, return the final data
            return data

    def __rfm_json_encode__(self):
        return self.data


def RegressionTestDictType(*args, **kwargs):
    class RegressionTestDictWithProto(RegressionTestDict):
        __init__ = functools.partialmethod(RegressionTestDict.__init__,
                                           *args, **kwargs)

    return RegressionTestDictWithProto


@functools.cache
def _load_ref_file(filename):
    '''Load and cache the contents of an external reference file'''
    loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
    with open(filename) as fp:
        return yaml.load(fp, Loader=loader)


class _ReferenceDict(RegressionTestDict):
    '''A specialized :class:`RegressionTestDict` for the test :attr:`reference`
    variable.

    On top of :class:`RegressionTestDict`, this type understands the ``$ref``
    special key, which points to an external references file.

    Any other top-level key that starts with a ``$`` -- either in the inline
    dictionary or in a per-test entry of an external references file -- is
    *reserved*: it is dropped upon construction and takes part neither in the
    type validation of the reference values nor in the reference lookup. This
    allows attaching comments or metadata to the reference data (e.g. through a
    ``$comment`` key) and keeps existing references forward compatible with
    special keys that may be introduced in future versions. The ``$index`` key
    retains its usual meaning.
    '''
    # Reference dictionary value type
    _REF3_TYPE = typ.Tuple[~Deferrable, ~Deferrable, ~Deferrable]
    _REF4_TYPE = typ.Tuple[~Deferrable, ~Deferrable,
                           ~Deferrable, ~Deferrable]
    _REFTUPLE_TYPE = _REF3_TYPE | _REF4_TYPE | XfailRef
    _VALUE_TYPE = typ.Dict[str, _REFTUPLE_TYPE]

    #: Special keys with a defined meaning; these are consumed by the relevant
    #: code paths and are *not* dropped by :meth:`_consume_special_keys`.
    _RESERVED_KEYS = ('$index', '$ref')

    def __init__(self, user_dict=None):
        user_dict = user_dict or {}
        self.__ref_file = user_dict.pop('$ref', None)
        self.__resolved = False
        if self.__ref_file:
            # Reset the user dictionary; it will be populated from the
            # external reference file upon first access
            user_dict = {}
        else:
            self._consume_special_keys(user_dict)

        super().__init__(user_dict, value_type=self._VALUE_TYPE,
                         protocol='ref')

    @classmethod
    def _consume_special_keys(cls, user_dict):
        '''Drop in place all unknown ``$``-prefixed keys from ``user_dict``.

        Keys in :attr:`_RESERVED_KEYS` have a defined meaning and are left
        untouched.
        '''
        unknown = [k for k in user_dict
                   if isinstance(k, str) and k.startswith('$') and
                   k not in cls._RESERVED_KEYS]
        for k in unknown:
            del user_dict[k]

    def is_external(self):
        return self.__ref_file is not None

    def resolve_external_references(self, test):
        assert test is not None

        if not self.__ref_file or self.__resolved:
            return

        self.__test_entry_name = type(test).__name__
        ref_prefix = rt.runtime().get_option('general/0/reference_prefix')
        if ref_prefix is None:
            ref_prefix = test.prefix

        user_dict = self._read_ref_file(
            os.path.join(ref_prefix, self.__ref_file)
        )
        self._index = user_dict.pop('$index', None)
        self._consume_special_keys(user_dict)
        self.data = user_dict
        try:
            self.validate(self._VALUE_TYPE)
        except TypeError as err:
            raise ReferenceParseError(f'{self.__ref_file}: {err}') from err

        self.__resolved = True

    def __rfm_json_encode__(self):
        if self.__ref_file and not self.__resolved:
            return {'$ref': self.__ref_file}

        return super().__rfm_json_encode__()

    def _read_ref_file(self, filename):
        def _parse_ref_entry(key_path, val):
            key = '.'.join(str(k) for k in key_path)
            try:
                first = val[0]
            except (TypeError, IndexError):
                raise ReferenceParseError(
                    f'{filename}: invalid reference entry {key!r}: {val}'
                ) from None

            if first == '$xfail':
                return xfail(*val[1:-1], tuple(val[-1]))
            elif isinstance(first, str):
                raise ReferenceParseError(
                    f'{filename}: unknown modifier {first!r} in '
                    f'entry {key!r}: {val}'
                )
            else:
                return tuple(val)

        def _entry(key, val, key_path, max_depth):
            level = len(key_path) - 2
            if level == 0 and key == '$index':
                return tuple(val)

            if level < max_depth and isinstance(val, dict):
                return {k: _entry(k, v, key_path + [k], max_depth)
                        for k, v in val.items()}

            if level == max_depth:
                return _parse_ref_entry(key_path, val)

            return val

        ref_entries = _load_ref_file(os.path.abspath(filename))
        try:
            ref_yaml = ref_entries[self.__test_entry_name]
        except KeyError:
            return {}

        # Convert the yaml references to `reference`
        mkref = {}

        # Search for an index
        if '$index' in ref_yaml:
            index = tuple(ref_yaml['$index'])
            mkref['$index'] = index
            max_level = len(index)
        else:
            max_level = 1

        for key, val in ref_yaml.items():
            mkref[key] = _entry(
                key, val, [self.__test_entry_name, key], max_level
            )

        return mkref


class _ReferenceDictField(fields.TypedField):
    def __get__(self, obj, objtype):
        # External references are resolved lazily upon first access
        value = super().__get__(obj, objtype)
        if isinstance(value, _ReferenceDict):
            value.resolve_external_references(obj)

        return value

    def __set__(self, obj, value):
        value = remove_convertible(value)
        if isinstance(value, (ScopedDict, _ReferenceDict)):
            # Already converted; just set the field
            value = fields.Field.__set__(self, obj, value)
        else:
            value = _ReferenceDict(value)
            if not value.index and not value.is_external():
                value = ScopedDict(value.data)

        return fields.Field.__set__(self, obj, value)


class RegressionTest(RegressionTestPlugin, jsonext.JSONSerializable):
    '''Base class for regression tests.

    All regression tests must eventually inherit from this class.
    This class provides the implementation of the pipeline phases that the
    regression test goes through during its lifetime.

    This class accepts parameters at the *class definition*, i.e., the test
    class can be defined as follows:

    .. code-block:: python

       class MyTest(RegressionTest, param='foo', ...):

    where ``param`` is one of the following:

    :param pin_prefix: lock the test prefix to the directory where the current
        class lives.

    :param require_version: a list of ReFrame version specifications that this
        test is allowed to run. A version specification string can have one of
        the following formats:

        - ``VERSION``: Specifies a single version.
        - ``{OP}VERSION``, where ``{OP}`` can be any of ``>``, ``>=``, ``<``,
          ``<=``, ``==`` and ``!=``. For example, the version specification
          string ``'>=3.5.0'`` will allow the following test to be loaded
          only by ReFrame 3.5.0 and higher. The ``==VERSION`` specification
          is the equivalent of ``VERSION``.
        - ``V1..V2``: Specifies a range of versions.

        The test will be selected if *any* of the versions is satisfied, even
        if the versions specifications are conflicting.

    :param special: allow pipeline stage methods to be overriden in this class.

    .. note::
        .. versionchanged:: 2.19
           Base constructor takes no arguments.

        .. versionadded:: 3.3
           The ``pin_prefix`` class definition parameter is added.

        .. versionadded:: 3.7.0
           The ``require_verion`` class definition parameter is added.

    .. warning::
        .. versionchanged:: 3.4.2
           Multiple inheritance with a shared common ancestor is not allowed.

    '''

    _rfm_regression_class_kind = _RFM_TEST_KIND_COMPILE | _RFM_TEST_KIND_RUN

    def disable_hook(self, hook_name):
        '''Disable pipeline hook by name.

        :arg hook_name: The function name of the hook to be disabled.

        :meta private:
        '''
        self._disabled_hooks.add(hook_name)

    @property
    def disabled_hooks(self):
        return self._disabled_hooks

    @classmethod
    def pipeline_hooks(cls):
        ret = {}
        last = {}
        for hook in cls._rfm_hook_registry:
            for stage, always_last in hook.stages:
                if always_last:
                    try:
                        last[stage].append(hook.fn)
                    except KeyError:
                        last[stage] = [hook.fn]
                else:
                    try:
                        ret[stage].append(hook.fn)
                    except KeyError:
                        ret[stage] = [hook.fn]

        # Append the last hooks
        for stage, hooks in last.items():
            for fn in reversed(hooks):
                try:
                    ret[stage].append(fn)
                except KeyError:
                    ret[stage] = [fn]

        return ret

    #: List of programming environments supported by this test.
    #:
    #: The syntax of this attribute is exactly the same as of the
    #: :attr:`valid_systems` except that the ``a:b`` entries are invalid.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``required``
    #: :loggable: No
    #:
    #: .. seealso::
    #:    - `Environment features
    #:      <config_reference.html#config.environments.features>`__
    #:    - `Environment extras
    #:      <config_reference.html#config.environments.extras>`__
    #:
    #: .. versionchanged:: 2.12
    #:    Programming environments can now be specified using wildcards.
    #:
    #: .. versionchanged:: 2.17
    #:    Support for wildcards is dropped.
    #:
    #: .. versionchanged:: 3.3
    #:    Default value changed from ``[]`` to ``None``.
    #:
    #: .. versionchanged:: 3.6
    #:    Default value changed from ``None`` to ``required``.
    #:
    #: .. versionchanged:: 3.11
    #:    Extend syntax to support features and key/value pairs.
    #:
    #: .. versionchanged:: 4.11
    #:    Environment and feature names may now start with a digit and may
    #:    contain ``.`` and ``+``.
    valid_prog_environs = variable(typ.List[typ.Str[_VALID_ENV_SYNTAX]],
                                   loggable=False)

    #: List of systems or system features or system properties required by this
    #: test.
    #:
    #: Each entry in this list is a requirement and can have one of the
    #: following forms:
    #:
    #: - ``sysname``: The test is valid for system named ``sysname``.
    #: - ``sysname:partname``: The test is valid for the partition ``partname``
    #:   of system ``sysname``.
    #: - ``*``: The test is valid for any system.
    #: - ``*:partname``: The test is valid for any partition named ``partname``
    #:   in any system.
    #: - ``+feat``: The test is valid for all partitions that define feature
    #:   ``feat`` as a feature.
    #: - ``-feat``: The test is valid for all partitions that do not define
    #:   feature ``feat`` as a feature.
    #: - ``%key=val``: The test is valid for all partitions that define the
    #:   extra property ``key`` with the value ``val``.
    #:
    #: Multiple features and key/value pairs can be included in a single entry
    #: of the :attr:`valid_systems` list, in which case an AND operation on
    #: these constraints is implied. For example, the test defining the
    #: following will be valid for all systems that have define both ``feat1``
    #: and ``feat2`` and set ``foo=1``:
    #:
    #: .. code-block:: python
    #:
    #:    valid_systems = [r'+feat1 +feat2 %foo=1']
    #:
    #: Features and key/value pairs can also be combined with an explicit
    #: system partition combination in a single :attr:`valid_systems` entry. In
    #: this case, the resulting constraint means that the requested system
    #: partition combination is valid only if it also satisfies the feature and
    #: key/value pair specification. In the following example, the ``sys:part``
    #: system will only be selected if it also defines the ``foo`` feature:
    #:
    #: .. code-block:: python
    #:
    #:    valid_systems = [r'sys:part +foo']
    #:
    #: This case is generally useful in cases of parameterization of tests
    #: based on configuration settings as well as in cases where additional
    #: constraints can only be determined during the test initialization after
    #: its parameterization.
    #:
    #: Any partition/environment extra or
    #: :ref:`partition resource <scheduler-resources>` can be specified as a
    #: feature constraint without having to explicitly state this in the
    #: partition's/environment's feature list. For example, if ``key1`` is part
    #: of the partition/environment extras list, then ``+key1`` will select
    #: that partition or environment.
    #:
    #: For key/value pairs comparisons, ReFrame will automatically convert the
    #: value in the key/value spec to the type of the value of the
    #: corresponding entry in the partitions ``extras`` property. In the above
    #: example, if the type of ``foo`` property is integer, ``1`` will be
    #: converted to an integer value. If a conversion to the target type is not
    #: possible, then the requested key/value pair is not matched.
    #:
    #: Multiple entries in the :attr:`valid_systems` list are implicitly ORed,
    #: such that the following example implies that the test is valid for
    #: either ``sys1`` or for any other system that does not define ``feat``.
    #:
    #: .. code-block:: python
    #:
    #:    valid_systems = ['sys1', '-feat']
    #:
    #: :type: :class:`List[str]`
    #: :default: ``None``
    #: :loggable: No
    #:
    #: .. seealso::
    #:    - `System partition features
    #:      <config_reference.html#config.systems.partitions.features>`__
    #:    - `System partition extras
    #:      <config_reference.html#config.systems.partitions.extras>`__
    #:
    #: .. versionchanged:: 3.3
    #:    Default value changed from ``[]`` to ``None``.
    #:
    #: .. versionchanged:: 3.6
    #:    Default value changed from ``None`` to ``required``.
    #:
    #:  .. versionchanged:: 3.11
    #:     Extend syntax to support features and key/value pairs.
    #:
    #:   .. versionchanged:: 4.10
    #:      Support for combining an explicit system partition combination with
    #:      features and extras.
    #:
    #:   .. versionchanged:: 4.11
    #:      System, partition and feature names may now start with a digit and
    #:      may contain ``.`` and ``+``.
    valid_systems = variable(typ.List[typ.Str[_VALID_SYS_SYNTAX]],
                             loggable=False)

    #: A detailed description of the test.
    #:
    #: If this variable is not set explicitly, the description of a test
    #: registered with :func:`@simple_test
    #: <reframe.core.decorators.simple_test>` is set to the first line of the
    #: test class's docstring.
    #: If the test class does not define a docstring, it is inherited from the
    #: closest base class that defines one, ignoring the ReFrame built-in test
    #: classes.
    #: If no docstring is found, the description is the empty string.
    #:
    #: :type: :class:`str`
    #: :default: ``''``
    #: :loggable: Yes
    #:
    #: .. versionchanged:: 4.0
    #:    The default value is now the empty string.
    #:
    #: .. versionchanged:: 4.11
    #:    If not set, the test's description is derived from the test class's
    #:    docstring.
    descr = variable(str, value='', loggable=True)

    #: The path to the source file or source directory of the test.
    #:
    #: It must be a path relative to the :attr:`sourcesdir`, pointing to a
    #: subfolder or a file contained in :attr:`sourcesdir`. This applies also
    #: in the case where :attr:`sourcesdir` is a Git repository.
    #:
    #: If it refers to a regular file, this file will be compiled using the
    #: :class:`SingleSource <reframe.core.buildsystems.SingleSource>` build
    #: system.
    #: If it refers to a directory, ReFrame will try to infer the build system
    #: to use for the project and will fall back in using the :class:`Make
    #: <reframe.core.buildsystems.Make>` build system, if it cannot find a more
    #: specific one.
    #:
    #: :type: :class:`str`
    #: :default: ``''``
    #: :loggable: No
    sourcepath = variable(str, value='', loggable=False)

    #: The directory containing the test's resources.
    #:
    #: This directory may be specified with an absolute path or with a path
    #: relative to the location of the test. Its contents will always be copied
    #: to the stage directory of the test.
    #:
    #: This attribute may also accept a URL, in which case ReFrame will treat
    #: it as a Git repository and will try to clone its contents in the stage
    #: directory of the test.
    #:
    #: If set to :class:`None`, the test has no resources an no action is
    #: taken.
    #:
    #: :type: :class:`str` or :class:`None`
    #: :default: ``'src'`` if such a directory exists at the test level,
    #:    otherwise ``None``
    #: :loggable: No
    #:
    #: .. note::
    #:     .. versionchanged:: 2.9
    #:        Allow :class:`None` values to be set also in regression tests
    #:        with a compilation phase
    #:
    #:     .. versionchanged:: 2.10
    #:        Support for Git repositories was added.
    #:
    #:     .. versionchanged:: 3.0
    #:        Default value is now conditionally set to either ``'src'`` or
    #:        :class:`None`.
    sourcesdir = variable(str, typ.Dict[str, object], type(None),
                          value='src', loggable=False)

    #: .. versionadded:: 2.14
    #:
    #: The build system to be used for this test.
    #: If not specified, the framework will try to figure it out automatically
    #: based on the value of :attr:`sourcepath`.
    #:
    #: This field may be set using either a string referring to a concrete
    #: build system class name
    #: (see `build systems <#build-systems>`__) or an instance of
    #: :class:`reframe.core.buildsystems.BuildSystem`. The former is the
    #: recommended way.
    #:
    #:
    #: :type: :class:`str` or :class:`reframe.core.buildsystems.BuildSystem`.
    #: :default: :class:`None`.
    #: :loggable: No
    build_system = variable(type(None), field=BuildSystemField, value=None,
                            loggable=False)

    #: .. versionadded:: 3.0
    #:
    #: List of shell commands to be executed before compiling.
    #:
    #: These commands are emitted in the build script before the actual build
    #: commands generated by the selected `build system
    #: <#reframe.core.pipeline.RegressionTest.build_system>`__.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: No
    prebuild_cmds = variable(typ.List[str], value=[], loggable=False)

    #: .. versionadded:: 3.0
    #:
    #: List of shell commands to be executed after a successful compilation.
    #:
    #: These commands are emitted in the script after the actual build
    #: commands generated by the selected `build system
    #: <#reframe.core.pipeline.RegressionTest.build_system>`__.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: No
    postbuild_cmds = variable(typ.List[str], value=[], loggable=False)

    #: The name of the executable to be launched during the run phase.
    #:
    #: If this variable is undefined when entering the compile pipeline
    #: stage, it will be set to ``os.path.join('.', self.unique_name)``.
    #: Classes that override the compile stage may leave this variable
    #: undefined.
    #:
    #: :type: :class:`str`
    #: :default: :class:`required`
    #: :loggable: No
    #:
    #: .. versionchanged:: 3.7.3
    #:    Default value changed from ``os.path.join('.', self.unique_name)`` to
    #:    :class:`required`.
    executable = variable(str, loggable=False)

    #: List of options to be passed to the :attr:`executable`.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: No
    executable_opts = variable(typ.List[str], value=[], loggable=False)

    #: .. versionadded:: 2.20
    #:
    #: The container platform to be used for launching this test.
    #:
    #: This field is set automatically by the default container runtime
    #: associated with the current system partition. Users may also set this,
    #: explicitly overriding any partition setting. If the
    #: :attr:`~reframe.core.containers.ContainerPlatform.image` attribute of
    #: :attr:`container_platform` is set, then the test will run inside a
    #: container using the specified container runtime.
    #:
    #: .. code:: python
    #:
    #:    self.container_platform = 'Singularity'
    #:    self.container_platform.image = 'docker://ubuntu:18.04'
    #:    self.container_platform.command = 'cat /etc/os-release'
    #:
    #: If the test will run inside a container, the :attr:`executable` and
    #: :attr:`executable_opts` attributes are ignored. The container platform's
    #: :attr:`~reframe.core.containers.ContainerPlatform.command` will be used
    #: instead.
    #:
    #: .. note::
    #:
    #:    Only the run phase of the test will run inside the container.
    #:    If you enable the containerized run in a non run-only test, the
    #:    compilation phase will still run natively.
    #:
    #: :type: :class:`str` or
    #:     :class:`~reframe.core.containers.ContainerPlatform`.
    #: :default: the container runtime specified in the current system
    #:   partition's configuration (see also
    #:   :ref:`container-platform-configuration`).
    #: :loggable: No
    #:
    #: .. versionchanged:: 3.12.0
    #:    This field is now set automatically from the current partition's
    #:    configuration.
    container_platform = variable(ContainerPlatform, value=_NoRuntime(),
                                  loggable=False, allow_implicit=True)

    #: .. versionadded:: 3.0
    #:
    #: List of shell commands to execute before the parallel launch command.
    #:
    #: These commands do not execute in the context of ReFrame.
    #: Instead, they are emitted in the generated job script just before the
    #: actual job launch command.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: No
    prerun_cmds = variable(typ.List[str], value=[], loggable=False)

    #: .. versionadded:: 3.0
    #:
    #: List of shell commands to execute after the parallel launch command.
    #:
    #: See :attr:`prerun_cmds` for a more detailed description of the
    #: semantics.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: No
    postrun_cmds = variable(typ.List[str], value=[], loggable=False)

    #: List of files to be kept after the test finishes.
    #:
    #: By default, the framework saves the standard output, the standard error
    #: and the generated shell script that was used to run this test.
    #:
    #: These files will be copied over to the test's output directory
    #: during the :func:`cleanup` phase.
    #:
    #: Directories are also accepted in this field.
    #:
    #: Relative path names are resolved against the stage directory.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: Yes
    #:
    #: .. versionchanged:: 3.3
    #:    This field accepts now also file glob patterns.
    #:
    keep_files = variable(typ.List[str], value=[], loggable=True)

    #: List of files or directories (relative to the :attr:`sourcesdir`) that
    #: will be symlinked in the stage directory and not copied.
    #:
    #: You can use this variable to avoid copying very large files to the stage
    #: directory.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: Yes
    readonly_files = variable(typ.List[str], value=[], loggable=True)

    #: Set of tags associated with this test.
    #:
    #: This test can be selected from the frontend using any of these tags.
    #:
    #: :type: :class:`Set[str]`
    #: :default: an empty set
    #: :loggable: Yes
    tags = variable(typ.Set[str], value=set(), loggable=True)

    #: List of people responsible for this test.
    #:
    #: When the test fails, this contact list will be printed out.
    #:
    #: :type: :class:`List[str]`
    #: :default: ``[]``
    #: :loggable: Yes
    maintainers = variable(typ.List[str], value=[], loggable=True)

    #: Mark this test as a strict performance test.
    #:
    #: If a test is marked as non-strict, the performance checking phase will
    #: always succeed, unless the ``--strict`` command-line option is passed
    #: when invoking ReFrame.
    #:
    #: :type: boolean
    #: :default: :class:`True`
    #: :loggable: Yes
    strict_check = variable(typ.Bool, value=True, loggable=True)

    #: Number of tasks required by this test.
    #:
    #: If the number of tasks is set to zero or a negative value, ReFrame will
    #: try to flexibly allocate the number of tasks based on the command line
    #: option :option:`--flex-alloc-nodes`. A negative number is used to
    #: indicate the minimum number of tasks required for the test. In this case
    #: the minimum number of tasks is the absolute value of the number, while
    #: Setting :attr:`num_tasks` to zero is equivalent to setting it to
    #: :attr:`-num_tasks_per_node
    #: <reframe.core.pipeline.RegressionTest.num_tasks_per_node>`.
    #:
    #: Setting :attr:`num_tasks` to :obj:`None` has a scheduler-specific
    #: interpretation, but in principle, passes the responsibility of producing
    #: a correct job script to the user by setting the appropriate scheduler
    #: options. More specifically, the different backends interpret the
    #: :obj:`None` :attr:`num_tasks` as follows:
    #:
    #: - ``flux``: not applicable.
    #: - ``local``: not applicable.
    #: - ``lsf``: Neither the ``-nnodes`` nor the ``-n`` will be emitted.
    #: - ``oar``: Resets it to ``1``.
    #: - ``pbs``: The ``-lselect`` option will not be emitted.
    #: - ``sge``: not applicable.
    #: - ``slurm``: Neither the ``--ntasks`` nor the ``--nodes`` option (if the
    #:   :attr:`~config.systems.partitions.sched_options.use_nodes_option` is
    #:   specified) will be emitted.
    #: - ``squeue``: See ``slurm`` backend.
    #: - ``torque``: See ``pbs`` backend.
    #:
    #: :type: integral or :obj:`None`
    #: :default: ``1``
    #: :loggable: Yes
    #:
    #: .. note::
    #:     .. versionchanged:: 2.15
    #:        Added support for flexible allocation of the number of tasks
    #:        if the number of tasks is set to ``0``.
    #:     .. versionchanged:: 2.16
    #:        Negative :attr:`num_tasks` is allowed for specifying the minimum
    #:        number of required tasks by the test.
    #:     .. versionchanged:: 4.1
    #:        Allow :attr:`num_tasks` to be :obj:`None`.
    #:     .. versionchanged:: 4.8
    #:        ``pbs`` and ``torque`` backends interpret ``num_tasks=None``.
    num_tasks = variable(int, type(None), value=1, loggable=True)

    #: Number of tasks per node required by this test.
    #:
    #: Ignored if :class:`None`.
    #:
    #: :type: integral or :class:`None`
    #: :default: :class:`None`
    #: :loggable: Yes
    num_tasks_per_node = variable(int, type(None), value=None, loggable=True)

    #: Number of GPUs per node required by this test.
    #: This attribute is translated internally to the ``_rfm_gpu`` resource.
    #: For more information on test resources, have a look at the
    #: :attr:`extra_resources` attribute.
    #:
    #: :type: integral or :const:`None`
    #: :default: :const:`None`
    #: :loggable: Yes
    #:
    #: .. versionchanged:: 4.0.0
    #:    The default value changed to :const:`None`.
    num_gpus_per_node = variable(int, type(None), value=None, loggable=True)

    #: Number of CPUs per task required by this test.
    #:
    #: Ignored if :class:`None`.
    #:
    #: :type: integral or :class:`None`
    #: :default: :class:`None`
    #: :loggable: Yes
    num_cpus_per_task = variable(int, type(None), value=None, loggable=True)

    #: Number of tasks per core required by this test.
    #:
    #: Ignored if :class:`None`.
    #:
    #: :type: integral or :class:`None`
    #: :default: :class:`None`
    #: :loggable: Yes
    num_tasks_per_core = variable(int, type(None), value=None, loggable=True)

    #: Number of tasks per socket required by this test.
    #:
    #: Ignored if :class:`None`.
    #:
    #: :type: integral or :class:`None`
    #: :default: :class:`None`
    #: :loggable: Yes
    num_tasks_per_socket = variable(int, type(None), value=None, loggable=True)

    #: Specify whether this tests needs simultaneous multithreading enabled.
    #:
    #: Ignored if :class:`None`.
    #:
    #: :type: boolean or :class:`None`
    #: :default: :class:`None`
    #: :loggable: Yes
    use_multithreading = variable(typ.Bool, type(None), value=None,
                                  loggable=True)

    #: .. versionadded:: 3.0
    #:
    #: The maximum time a job can be pending before starting running.
    #:
    #: Time duration is specified as of the :attr:`time_limit` attribute.
    #:
    #: :type: :class:`str` or :class:`datetime.timedelta`
    #: :default: :class:`None`
    #: :loggable: Yes
    max_pending_time = variable(type(None), typ.Duration, value=None,
                                allow_implicit=True, loggable=True)

    #: Specify whether this test needs exclusive access to nodes.
    #:
    #: :type: boolean
    #: :default: :class:`False`
    #: :loggable: Yes
    exclusive_access = variable(typ.Bool, value=False, loggable=True)

    #: Always execute this test locally.
    #:
    #: :type: boolean
    #: :default: :class:`False`
    #: :loggable: Yes
    local = variable(typ.Bool, value=False, loggable=True)

    #: The performance reference values for this test.
    #:
    #: The reference values are specified as a scoped dictionary keyed on the
    #: performance variables defined in :attr:`perf_patterns` and scoped under
    #: the system/partition combinations.
    #: The reference itself is a four-tuple that contains the reference value,
    #: the lower and upper thresholds, and the measurement unit.
    #:
    #: For non-zero reference values, lower and upper thresholds are
    #: percentages -/+ from the reference value in decimal form.
    #:
    #: When a reference value of ``0`` is expected, lower and upper
    #: thresholds are interpreted as absolute values.
    #:
    #: An example follows:
    #:
    #: .. code:: python
    #:
    #:    self.reference = {
    #:        'sys0:part0': {
    #:            'perfvar0': (50, -0.1, 0.1, 'Gflop/s'),
    #:            'perfvar1': (20, -0.1, 0.1, 'GB/s')
    #:        },
    #:        'sys0:part1': {
    #:            'perfvar0': (100, -0.1, 0.1, 'Gflop/s'),
    #:            'perfvar1':  (40, -0.1, 0.1, 'GB/s')
    #:        }
    #:    }
    #:
    #: To better understand how to set the performance reference tuple, here
    #: are some examples with positive, negative, and zero reference values:
    #:
    #:   ============================== ============  ==========  ===========
    #:   **Performance Tuple**          **Expected**  **Lowest**  **Highest**
    #:   ``(100, -0.01, 0.02, 'MB/s')`` 100 MB/s      99 MB/s     102 MB/s
    #:   ``(100, -0.01, None, 'MB/s')`` 100 MB/s      99 MB/s     inf MB/s
    #:   ``(100, None, 0.02, 'MB/s')``  100 MB/s      -inf MB/s   102 MB/s
    #:   ``(-100, -0.01, 0.02, 'C')``     -100 C        -101 C      -98 C
    #:   ``(-100, -0.01, None, 'C')``     -100 C        -101 C      inf C
    #:   ``(-100, None, 0.02, 'C')``      -100 C        -inf C      -98 C
    #:   ``(0, -2, 5, 'C')``                 0 C          -2 C        5 C
    #:   ============================== ============  ==========  ===========
    #:
    #: During the performance stage of the pipeline, the reference tuple
    #: elements, except the unit, are passed to the
    #: :func:`~reframe.utility.sanity.assert_reference` function along with the
    #: obtained performance value to assess whether the test
    #: passes or fails the performance check.
    #:
    #: Marking expected failures
    #: -------------------------
    #:
    #: .. versionadded:: 4.9
    #:
    #: You can mark any performance reference tuple as an expected failure
    #: using the :func:`~reframe.core.builtins.xfail` builtin as follows:
    #:
    #: .. code-block:: python
    #:
    #:     self.reference = {
    #:         'sys0:part0': {
    #:             'perfvar0': xfail('bug 123', (50, -0.1, 0.1, 'Gflop/s')),
    #:             'perfvar1': (20, -0.1, 0.1, 'GB/s')
    #:         }
    #:     }
    #:
    #: If the test fails in ``perfvar0`` then this will be marked as an
    #: expected failure and the message `"bug 123"` will be printed. If it
    #: passes, it will be marked as an unexpected pass and the test will be
    #: counted as a failure.
    #:
    #: Α test may contain references for multiple performance variables, some
    #: of which may be marked as expected failures. The following rules govern
    #: the outcome of the test:
    #:
    #: - If any performance variable fails, regardless of how the rest are
    #:   marked, then the test is a failure and its state is ``FAIL``.
    #: - If any performance variable that is marked as an expected failure
    #:   passes, then the test is a failure and its state is ``XPASS``.
    #: - If all performance variables that are marked as expected failures fail
    #:   and all the rest pass, then the test is successful and its state is
    #:   ``XFAIL``.
    #: - If all performance variables pass and none of them is marked as an
    #:   expected failure, then the test is successful and its state is
    #:   ``PASS``.
    #:
    #: Custom performance reference indexing
    #: -------------------------------------
    #:
    #: .. versionadded:: 4.10
    #:
    #: By default, the reference dictionary is indexed by the system and/or
    #: system/partition combination. However, references may also depend on
    #: test variables and/or parameters as well as partition configuration
    #: options, such as the processor and/or device details. In such cases,
    #: using a custom reference index is desirable as it expresses better the
    #: intent of the test.
    #:
    #: To create a custom indexing, the special ``$index`` key must be added.
    #: This is a tuple of test attribute names or some special keys, which we
    #: will describe later. The special ``$index`` key is consumed upon
    #: creation and the rest of the dictionary must contain as many levels as
    #: index keys. Each level's keys correspond to possible values of the
    #: corresponding attribute or the special keys of the index. Here is an
    #: example test:
    #:
    #: .. code-block:: python
    #:
    #:    class MyTest(rfm.RunOnlyRegressionTest):
    #:        p = parameter(['foo', 'bar'])
    #:        q = parameter([1, 2, 3])
    #:        reference = {
    #:            '$index': ('p', 'q'),
    #:            'foo': {
    #:                1: {'throughput': (80, -0.1, 0.2, 'it/s')},
    #:                2: {'throughput': (95, -0.1, 0.2, 'it/s')},
    #:                3: {'throughput': (100, -0.1, 0.2, 'it/s')},
    #:            },
    #:            'bar': {
    #:                1: {'throughput': (40, -0.1, 0.2, 'it/s')},
    #:                2: {'throughput': (45, -0.1, 0.2, 'it/s')},
    #:                3: {'throughput': (50, -0.1, 0.2, 'it/s')},
    #:            }
    #:        }
    #:        ...
    #:
    #:        @performance_function('it/s'):
    #:        def throughput(self):
    #:            return sn.extractsingle(r'Throughput: (\S+)', self.stdout, 1, float)
    #:
    #: During the performance pipeline stage, ReFrame will resolve the test
    #: reference using the test's instance ``p`` and ``q`` attributes and will
    #: pick the right reference tuples for the defined performance variables.
    #: Note that ``p`` and ``q`` could be any test attribute and not just test
    #: parameters or variables. As mentioned previously, in addition to test
    #: attributes, the following special keys can be used in the ``$index``:
    #:
    #: - ``$system``: the current system name (equivalent to
    #:   ``self.current_system.name``).
    #: - ``$partition``: the current partition full name (equivalent to
    #:    ``self.current_partition.fullname``).
    #: - ``$environ``: the current environment name (equivalent to
    #:   ``self.current_environ.name``).
    #: - ``$processor.<attr>``: an attribute of the current partition's
    #:   :attr:`~reframe.core.systems.SystemPartition.processor` (equivelant to
    #:   ``self.current_partition.processor.<attr>``).
    #: - ``$dev.<devtype>.<attr>``: an attribute of a specific
    #:   :class:`~reframe.core.systems.DeviceInfo` type from the current
    #:   partition (equivalent to
    #:   ``self.current_partition.select_devices(<devtype>)[0].<attr>). For
    #:   example, the ``$dev.gpu.model`` would retrieve the current partition's
    #:   GPU model as an index key.
    #:
    #: Missing index keys
    #: ^^^^^^^^^^^^^^^^^^
    #:
    #: If a key is missing and is a string, the framework will treat the
    #: reference dict keys at that level as anchored regular expressions and
    #: will match the attribute value against them. The value of the first
    #: matching key is used. This allows a single entry to act as a fallback
    #: for many keys (e.g. ``r'foo.*'`` will match all keys starting with
    #: ``foo``).
    #:
    #: If at any given level, no key has been matched, the framework will look
    #: for a special test protocol method defined as
    #:
    #: .. code-block:: python
    #:
    #:    def __ref_missing_<subindex>__(self, data, key):
    #:        ...
    #:
    #: where ``<subindex>`` is the index name for that level with special
    #: characters normalized with underscores, ``data`` is the sub-dictionary
    #: at that level and ``key`` is the attribute value that is being looked
    #: up. The method must return a value of the same type as the values of the
    #: ``data`` subdictionary or raise a :class:`KeyError`. The use of such a
    #: method is useful when a more complex logic is needed to determine the
    #: actual reference that cannot be captured by a regex. The following
    #: example shows how this method can be used to achieve the same effect as
    #: the ``r'foo.*'`` regex:
    #:
    #: .. code-block:: python
    #:
    #:    def __ref_missing_processor_arch__(self, data, key):
    #:        if key.startswith('foo'):
    #:            return data['foo']
    #:
    #:        raise KeyError(key)
    #:
    #: Finally, if none of the above lookup methods succeeds, no reference
    #: will be used.
    #:
    #: .. _external-references:
    #:
    #: External references
    #: -------------------
    #:
    #: .. versionadded:: 4.10
    #:
    #: Reference data may be kept in a separate YAML file instead of in the
    #: test class. This is useful when references need to be kept in a separate
    #: repository with different visibility or access rules, or when
    #: reference-only updates are desired so that reference values can be
    #: edited without changing test code.
    #:
    #: External references can be specified by using the ``$ref`` special key
    #: in the :attr:`reference` dictionary:
    #:
    #: .. code-block:: python
    #:
    #:     reference = {'$ref': 'refs.yaml'}
    #:
    #: The file is looked up under a *reference prefix* directory. This
    #: directory can be set via the :attr:`~config.general.reference_prefix`
    #: configuration option or the :envvar:`RFM_REFERENCE_PREFIX`. When not
    #: explicitly set, it defaults to the test's :attr:`prefix` directory
    #: (i.e., the directory containing the test file).
    #:
    #: Reference files are loaded lazily, upon the first access of the
    #: :attr:`reference` variable, which normally happens in the performance
    #: stage, and each file is parsed only once. As a result, a missing or
    #: invalid reference file is not reported when the test is loaded, but
    #: it makes the test fail in the performance stage. Reference files can be
    #: validated without running the tests using the :option:`--dry-run`
    #: option.
    #:
    #: A reference file can contain references for multiple tests as in the
    #: following example:
    #:
    #: .. code-block:: yaml
    #:
    #:     TestA:
    #:       'sys0:part0':
    #:         copy_bw: [23890, -0.10, 0.30, 'MB/s']
    #:         triad_bw: [17064, -0.05, 0.50, 'MB/s']
    #:       'sys0:part1':
    #:         copy_bw: [30100, -0.10, 0.30, 'MB/s']
    #:         triad_bw: ['$xfail', 'known issue', [22000, -0.05, 0.50, 'MB/s']]
    #:
    #:     TestB:
    #:       $index: [num_tasks]
    #:       1:
    #:         throughput: [80, -0.1, 0.2, 'MB/s']
    #:       4:
    #:         throughput: [100, -0.1, 0.2, 'MB/s']
    #:
    #: Tests in the reference file are indexed by the class name (e.g.
    #: ``TestA``) and the references follow the same structure as the
    #: :attr:`reference` dictionary inside the test, except that reference
    #: tuples are now lists. A custom index can also be specified for external
    #: references using the ``$index`` special key as for the inline
    #: references. Expected failures can also be marked using the syntax:
    #:
    #: .. code-block:: yaml
    #:
    #:     ['$xfail', 'message', <reftuple>]
    #:
    #: For a step-by-step example, see :ref:`howto-reference-index` in the
    #: :doc:`howto`.
    #:
    #: Any top-level key starting with a ``$`` other than ``$index`` and
    #: ``$ref`` (both inline and in a per-test entry of an external file) is
    #: reserved and silently ignored. This can be used to annotate the
    #: reference data, e.g. with a ``$comment`` key.
    #:
    #: :type: A dictionary with a special structure as described above.
    #:   The elements of reference tuples cannot be deferrable expressions.
    #: :default: ``{}``
    #: :loggable: No
    #:
    #: .. note::
    #:    The reference values dictionary is implemented as a special case of
    #:    the :class:`RegressionTestDict` that adds support for external
    #:    references.
    #:
    #: .. note::
    #:     .. versionchanged:: 3.0
    #:        The measurement unit is required. The user should explicitly
    #:        specify :class:`None` if no unit is available.
    #:
    #:     .. versionchanged:: 3.8.0
    #:        The unit in the reference tuple is again optional, but it is
    #:        recommended to use it for clarity.
    #:
    #:     .. versionchanged:: 4.0.0
    #:        Deferrable expressions are not allowed in reference tuples.
    #:
    #:     .. versionchanged:: 4.8
    #:        Treat thresholds as absolute values when reference is zero.
    #:
    #:     .. versionchanged:: 4.9
    #:        Support marking reference tuples as expected failures.
    #:
    #:     .. versionadded:: 4.10
    #:        Support for custom reference indexes as well as external
    #:        references.
    #:
    #:     .. versionchanged:: 4.11
    #:        Unknown ``$``-prefixed top-level keys are now ignored instead of
    #:        raising a validation error.
    #:
    #:     .. versionchanged:: 4.11.1
    #:        External references are loaded lazily.
    reference = variable(_ReferenceDict, field=_ReferenceDictField, value={},
                         allow_implicit=True, loggable=False)

    #: Require that a reference is defined for each system that this test is
    #: run on.
    #:
    #: If this is set and a reference is not found for the current system, the
    #: test will fail.
    #:
    #: :type: boolean
    #: :default: :const:`False`
    #: :loggable: No
    #:
    #: .. versionadded:: 4.0.0
    require_reference = variable(typ.Bool, value=False, loggable=False)

    #: Patterns for checking the sanity of this test.
    #:
    #: If not set, a sanity error may be raised during sanity checking if no
    #: other sanity checking functions already exist.
    #:
    #: :type: A deferrable expression (i.e., the result of a :doc:`sanity
    #:     function </deferrable_functions_reference>`)
    #: :default: :class:`required`
    #: :loggable: No
    #:
    #: .. note::
    #:    .. versionchanged:: 2.9
    #:       The default behaviour has changed and it is now considered a
    #:       sanity failure if this attribute is set to :class:`required`.
    #:
    #:       If a test does not care about its output, this must be stated
    #:       explicitly as follows:
    #:
    #:       ::
    #:
    #:           self.sanity_patterns = sn.assert_true(1)
    #:
    #:    .. versionchanged:: 3.6
    #:       The default value has changed from ``None`` to ``required``.
    #:
    #: .. note::
    #:
    #:    You are advised to follow the new syntax for defining the sanity
    #:    check of the test using the builtin :func:`@sanity_function
    #:    <reframe.core.builtins.sanity_function>` decorator.
    sanity_patterns = variable(_DeferredExpression, loggable=False)

    #: Patterns for verifying the performance of this test.
    #:
    #: If set to :class:`None`, no performance checking will be performed.
    #:
    #: :type: A dictionary with keys of type :class:`str` and deferrable
    #:     expressions (i.e., the result of a :doc:`sanity function
    #:     </deferrable_functions_reference>`) as values.
    #:     :class:`None` is also allowed.
    #: :default: :class:`None`
    #: :loggable: No
    #:
    #: .. note::
    #:
    #:    You are advised to follow the new syntax for defining performance
    #:    variables in your tests using either the :func:`@performance_function
    #:    <reframe.core.builtins.performance_function>` builtin or the
    #:    :attr:`perf_variables`.
    perf_patterns = variable(typ.Dict[str, _DeferredExpression], type(None),
                             loggable=False)

    #: The performance variables associated with the test.
    #:
    #: In this context, a performance variable is a key-value pair, where the
    #: key is the desired variable name and the value is the deferred
    #: performance expression (i.e. the result of a :ref:`deferrable
    #: performance function<deferrable-performance-functions>`) that computes
    #: or extracts the performance variable's value.
    #:
    #: By default, ReFrame will populate this field during the test's
    #: instantiation with all the member functions decorated with the
    #: :func:`@performance_function
    #: <reframe.core.builtins.performance_function>` decorator.
    #: If no performance functions are present in the class, no performance
    #: checking or reporting will be carried out.
    #:
    #: This mapping may be extended or replaced by other performance variables
    #: that may be defined in any pipeline hook executing before the
    #: performance stage. To this end, deferred performance functions can be
    #: created inline using the utility
    #: :func:`~reframe.utility.sanity.make_performance_function`.
    #:
    #: :type: A dictionary with keys of type :class:`str` and deferred
    #:     performance expressions as values (see
    #:     :ref:`deferrable-performance-functions`).
    #: :default: Collection of performance variables associated to each of
    #:     the member functions decorated with the :func:`@performance_function
    #:     <reframe.core.builtins.performance_function>`
    #:     decorator.
    #: :loggable: No
    #:
    #: .. versionadded:: 3.8.0
    perf_variables = variable(typ.Dict[str, _DeferredPerformanceExpression],
                              value={}, loggable=False)

    #: List of modules to be loaded before running this test.
    #:
    #: These modules will be loaded during the :func:`setup` phase.
    #:
    #: :type: :class:`List[str]` or :class:`Dict[str, object]`
    #: :default: ``[]``
    #: :loggable: Yes
    modules = variable(typ.List[str], typ.List[typ.Dict[str, object]],
                       value=[], loggable=True)

    #: Environment variables to be set before running this test.
    #:
    #: The value of the environment variables can be of any type. ReFrame will
    #: invoke :func:`str` on it whenever it needs to emit it in a script.
    #:
    #: :type: :class:`Dict[str, object]`
    #: :default: ``{}``
    #: :loggable: Yes
    #:
    #: .. versionadded:: 4.0.0
    env_vars = variable(typ.Dict[str, str],
                        typ.Dict[str, object], value={}, loggable=True)
    # NOTE: We still keep the original type, just to allow setting this
    # variable from the command line, because otherwise, ReFrame will not know
    # how to convert a value to an arbitrary object.

    #: Environment variables to be set before running this test.
    #:
    #: This is an alias of :attr:`env_vars`.
    #:
    #: .. deprecated:: 4.0.0
    #:    Please use :attr:`env_vars` instead.
    variables = deprecate(variable(alias=env_vars),
                          "the use of 'variables' is deprecated; "
                          "please use 'env_vars' instead")

    #: Time limit for this test.
    #:
    #: Time limit is specified as a string in the form
    #: ``<days>d<hours>h<minutes>m<seconds>s`` or as number of seconds. If set
    #: to :class:`None`, the
    #: :attr:`~reframe.core.systems.SystemPartition.time_limit` of the current
    #: system partition will be used.
    #:
    #: :type: :class:`str` or :class:`float` or :class:`int`
    #: :default: :class:`None`
    #: :loggable: Yes
    #:
    #: .. note::
    #:    .. versionchanged:: 2.15
    #:       This attribute may be set to :class:`None`.
    #:
    #: .. warning::
    #:    .. versionchanged:: 3.0
    #:       The old syntax using a ``(h, m, s)`` tuple is deprecated.
    #:
    #:    .. versionchanged:: 3.2
    #:       - The old syntax using a ``(h, m, s)`` tuple is dropped.
    #:       - Support of `timedelta` objects is dropped.
    #:       - Number values are now accepted.
    #:
    #:    .. versionchanged:: 3.5.1
    #:       The default value is now :class:`None` and it can be set globally
    #:       per partition via the configuration.
    time_limit = variable(type(None), typ.Duration, value=None,
                          allow_implicit=True, loggable=True)

    #: .. versionadded:: 3.5.1
    #:
    #: The time limit for the build job of the regression test.
    #:
    #: It is specified similarly to the :attr:`time_limit` attribute.
    #:
    #: :type: :class:`str` or :class:`float` or :class:`int`
    #: :default: :class:`None`
    #: :loggable: Yes
    build_time_limit = variable(type(None), typ.Duration, value=None,
                                allow_implicit=True, loggable=True)

    #: .. versionadded:: 2.8
    #:
    #: Extra resources for this test.
    #:
    #: This field is for specifying custom resources needed by this test. These
    #: resources are defined in the `configuration
    #: <config_reference.html#.systems[].partitions[].resources>`__ of a system
    #: partition. For example, assume that two additional resources, named
    #: ``gpu`` and ``datawarp``, are defined in the configuration file as
    #: follows:
    #:
    #: ::
    #:
    #:     'resources': [
    #:         {
    #:             'name': 'gpu',
    #:             'options': ['--gres=gpu:{num_gpus_per_node}']
    #:         },
    #:         {
    #:             'name': 'datawarp',
    #:             'options': [
    #:                 '#DW jobdw capacity={capacity}',
    #:                 '#DW stage_in source={stagein_src}'
    #:             ]
    #:         }
    #:     ]
    #:
    #: A regression test may then instantiate the above resources by setting
    #: the :attr:`extra_resources` attribute as follows:
    #:
    #: ::
    #:
    #:     self.extra_resources = {
    #:         'gpu': {'num_gpus_per_node': 2}
    #:         'datawarp': {
    #:             'capacity': '100GB',
    #:             'stagein_src': '/foo'
    #:         }
    #:     }
    #:
    #: The generated batch script (for Slurm) will then contain the following
    #: lines:
    #:
    #: ::
    #:
    #:     #SBATCH --gres=gpu:2
    #:     #DW jobdw capacity=100GB
    #:     #DW stage_in source=/foo
    #:
    #: Notice that if the resource specified in the configuration uses an
    #: alternative directive prefix (in this case ``#DW``), this will replace
    #: the standard prefix of the backend scheduler (in this case ``#SBATCH``)
    #:
    #: If the resource name specified in this variable does not match a
    #: resource name in the partition configuration, it will be simply ignored.
    #: The :attr:`num_gpus_per_node` attribute translates internally to the
    #: ``_rfm_gpu`` resource, so that setting
    #: ``self.num_gpus_per_node = 2`` is equivalent to the following:
    #:
    #: ::
    #:
    #:     self.extra_resources = {'_rfm_gpu': {'num_gpus_per_node': 2}}
    #:
    #: :type: :class:`Dict[str, Dict[str, object]]`
    #: :default: ``{}``
    #: :loggable: No
    #:
    #: .. note::
    #:    .. versionchanged:: 2.9
    #:       A new more powerful syntax was introduced
    #:       that allows also custom job script directive prefixes.
    extra_resources = variable(typ.Dict[str, typ.Dict[str, object]],
                               value={}, loggable=False)

    #: .. versionadded:: 3.3
    #:
    #: Always build the source code for this test locally. If set to
    #: :class:`False`, ReFrame will spawn a build job on the partition where
    #: the test will run. Setting this to :class:`False` is useful when
    #: cross-compilation is not supported on the system where ReFrame is run.
    #: Normally, ReFrame will mark the test as a failure if the spawned job
    #: exits with a non-zero exit code. However, only certain scheduler
    #: backends can retrieve the job's exit code reliably and these are the
    #: ``local``, ``pbs``, ``slurm`` and ``ssh``. For the rest of the backends,
    #: the user should make sure to provide an appropriate sanity check.
    #:
    #: .. tip::
    #:    For normal tests (build + run) where ``build_locally=False`` and a
    #:    scheduler backend that cannot retrieve the job's exit code is used,
    #:    the sanity of the build must be checked in a post-compile hook
    #:    raising a :class:`~reframe.core.exceptions.BuildError` in case of
    #:    errors.
    #:
    #: :type: boolean
    #: :default: :class:`True`
    #: :loggable: Yes
    build_locally = variable(typ.Bool, value=True, loggable=True)

    #: .. versionadded:: 4.2
    #:
    #: Extra options to be passed to the child CI pipeline generated for this
    #: test using the :option:`--ci-generate` option.
    #:
    #: This variable is a dictionary whose keys refer the CI generate backend
    #: and the values can be in any CI backend-specific format.
    #:
    #: Currently, the only key supported is ``'gitlab'`` and the values is a
    #: Gitlab configuration in JSON format. For example, if we want a pipeline
    #: to run only when files in ``backend`` or ``src/main.c`` have changed,
    #: this variable should be set as follows:
    #:
    #: .. code-block:: python
    #:
    #:    ci_extras = {
    #:        'only': {'changes': ['backend/*', 'src/main.c']}
    #:    }
    #:
    #: :type: :class:`dict`
    #: :default: ``{}``
    #: :loggable: No
    ci_extras = variable(typ.Dict[typ.Str['gitlab'], object], value={},
                         loggable=False)

    # Special variables

    #: Dry-run mode
    #:
    #: :loggable: No
    _rfm_dry_run = variable(typ.Bool, value=False, loggable=False)

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)

        # Prepare initialization of test defaults (variables and parameters are
        # injected after __new__ has returned, so we schedule this function
        # call as a pre-init hook).
        obj.__deferred_rfm_init = obj.__rfm_init__()

        # Build pipeline hook registry and add the pre-init hook
        cls._rfm_pipeline_hooks = cls._process_hook_registry()
        cls._rfm_pipeline_hooks['pre___init__'] = [obj.__pre_init__]

        # Attach the hooks to the pipeline stages
        for stage in _PIPELINE_STAGES:
            cls._add_hooks(stage)

        return obj

    @final
    def __pre_init__(self):
        '''Initialize the test defaults from a pre-init hook.'''
        self.__deferred_rfm_init.evaluate()

        # Build the default performance dict
        for fn in self._rfm_perf_fns.values():
            self.perf_variables[fn._rfm_perf_key] = fn(self)

    def __init__(self):
        pass

    @classmethod
    def __init_subclass__(cls, *, special=False, pin_prefix=False,
                          custom_prefix=None, require_version=None, **kwargs):
        super().__init_subclass__()
        cls._rfm_override_final = special

        if require_version:
            cls._rfm_required_version = require_version
        elif not hasattr(cls, '_rfm_required_version'):
            cls._rfm_required_version = []

        # Set the test prefix
        #
        # First check if the current test pins the prefix and store this, so
        # as to reuse in derived tests
        curr_prefix = os.path.abspath(
            os.path.dirname(inspect.getfile(cls))
        )
        if pin_prefix:
            cls._rfm_pinned_prefix = curr_prefix

        if custom_prefix:
            prefix = custom_prefix
        else:
            if osext.is_interactive():
                prefix = os.getcwd()
            else:
                try:
                    prefix = cls._rfm_pinned_prefix
                except AttributeError:
                    prefix = curr_prefix

        cls._rfm_prefix = prefix

        #  If not a builtin class and if the docstring is not defined, inherit
        #  it from the base class
        builtin_test_cls = {
            'RegressionTest',
            'CompileOnlyRegressionTest',
            'RunOnlyRegressionTest'
        }
        for c in (cls, *cls._rfm_bases):
            if c.__doc__ is not None and c.__name__ not in builtin_test_cls:
                cls.__doc__ = c.__doc__
                break

    @deferrable
    def __rfm_init__(self):
        self._perfvalues = {}

        # Static directories of the regression check
        if (self.sourcesdir == 'src' and
            not os.path.isdir(os.path.join(self._rfm_prefix,
                                           self.sourcesdir))):
            self.sourcesdir = None

        # Runtime information of the test
        self._current_partition = None
        self._current_environ = None

        # Associated job
        self._job = None

        # Dynamic paths of the regression check; will be set in setup()
        self._stagedir = None
        self._outputdir = None
        self._stdout = None
        self._stderr = None

        # Compilation process output
        self._build_job = None
        self._compile_proc = None

        # List of dependencies specified by the user
        self._userdeps = []

        # Weak reference to the test case associated with this check
        self._case = None

        if rt.runtime().get_option('general/0/non_default_craype'):
            self._cdt_environ = Environment(
                name='__rfm_cdt_environ',
                env_vars={
                    'LD_LIBRARY_PATH': '$CRAY_LD_LIBRARY_PATH:$LD_LIBRARY_PATH'
                }
            )
        else:
            # Just an empty environment
            self._cdt_environ = Environment('__rfm_cdt_environ')

        # Disabled hooks
        self._disabled_hooks = set()

        # Default format for loggable timestamps in the test report
        # Logging handlers will override this formatting
        self._rfm_datefmt = r'%FT%T:z'

    @classmethod
    def _process_hook_registry(cls):
        '''Process and validate the pipeline hooks.'''

        _pipeline_hooks = {}
        for stage, hks in cls.pipeline_hooks().items():
            # Pop the stage pre_/post_ prefix
            stage_name = stage.split('_', maxsplit=1)[1]

            if stage_name not in _USER_PIPELINE_STAGES:
                raise ValueError(
                    f'invalid pipeline stage ({stage_name!r}) in class '
                    f'{cls.__qualname__!r}'
                )
            elif stage == 'pre_init':
                raise ValueError(
                    f'{stage} hooks are not allowed ({cls.__qualname__})'
                )
            elif stage == 'post_init':
                stage = 'post___init__'
            elif stage == 'post_compile':
                stage = 'post_compile_wait'
            elif stage == 'post_run':
                stage = 'post_run_wait'

            _pipeline_hooks[stage] = hks

        return _pipeline_hooks

    @classmethod
    def _add_hooks(cls, stage):
        '''Decorate the pipeline stages.'''

        pipeline_hooks = cls._rfm_pipeline_hooks
        fn = getattr(cls, stage)
        new_fn = attach_hooks(pipeline_hooks)(fn)
        setattr(cls, '_rfm_pipeline_fn_' + stage, new_fn)

    def __getattribute__(self, name):
        if name in _PIPELINE_STAGES:
            name = f'_rfm_pipeline_fn_{name}'

        return super().__getattribute__(name)

    def __getattr__(self, name):
        ''' Intercept the special builtin-related AttributeError.'''

        if (name in self._rfm_var_space and
            not self._rfm_var_space[name].is_defined()):
            raise AttributeError(
                f'required variable {name!r} has not been set'
            ) from None
        else:
            raise AttributeError(
                f'{type(self).__qualname__!r} object has no attribute {name!r}'
            )

    # Export read-only views to interesting fields

    @loggable
    @property
    def unique_name(self):
        '''The unique name of this test.

        :type: :class:`str`
        :loggable: Yes

        .. versionadded:: 3.10.0
        '''
        return self._rfm_unique_name

    @loggable
    @property
    def name(self):
        '''The name of the test.

        This is an alias of :attr:`display_name` but omitting any implicit
        parameters starting with ``.`` that are inserted by the
        :option:`--repeat`, :option:`--distribute` and other similar options.

        :loggable: Yes

        .. versionchanged:: 4.7

           The implicit parameters starting with special characters are now
           omitted.

        '''
        if hasattr(self, '_rfm_name'):
            return self._rfm_name

        # Remove any special parameters starting with `$`
        basename, *params = self.display_name.split(' ')
        name = basename
        for p in params:
            if not p.startswith('%.'):
                name += f' {p}'

        self._rfm_name = name
        return self._rfm_name

    @loggable
    @property
    def display_name(self):
        '''A human-readable version of the name this test.

        This name contains a string representation of the various parameters
        of this specific test variant.

        :type: :class:`str`
        :loggable: Yes

        .. note::
           The display name may not be unique.

        .. versionadded:: 3.10.0

        '''
        def _format_params(cls, info, prefix=' %'):
            name = ''
            for p, v in info['params'].items():
                format_fn = cls.raw_params[p].format
                name += f'{prefix}{p}={format_fn(v)}'

            for f, v in info['fixtures'].items():
                fixt = cls.fixture_space[f]
                if fixt.action == 'join':
                    continue

                name += _format_params(fixt.cls, v, f'{prefix}{f}.')

                # Append any variables set for the fixtures
                for var, val in fixt.variables.items():
                    name += f'{prefix}{f}.{var}={val}'

            return name

        if hasattr(self, '_rfm_display_name'):
            return self._rfm_display_name

        cls = type(self)
        basename = cls.__name__
        variant_info = cls.get_variant_info(self.variant_num, recurse=True)
        self._rfm_display_name = basename + _format_params(cls, variant_info)
        if self.is_fixture():
            # Add the variable info and scope
            fixt_data = self._rfm_fixt_data
            suffix = ''.join(f' %{k}={v}' for k,
                             v in fixt_data.variables.items())
            suffix += f' ~{fixt_data.scope_enc}'
            self._rfm_display_name += suffix

        return self._rfm_display_name

    @loggable
    @property
    def hashcode(self):
        '''The unique hash associated with this test.

        :type: :class:`str`
        :loggable: Yes
        '''
        if hasattr(self, '_rfm_hashcode'):
            return self._rfm_hashcode

        m = hashlib.sha256()
        if self.is_fixture():
            m.update(self.unique_name.encode('utf-8'))
        else:
            basename, *params = self.display_name.split(' %')
            m.update(basename.encode('utf-8'))
            for p in sorted(params):
                m.update(p.encode('utf-8'))

        self._rfm_hashcode = m.hexdigest()[:8]
        return self._rfm_hashcode

    @loggable
    @property
    def short_name(self):
        '''A short version of the test's display name.

        The shortened version coincides with the :attr:`unique_name` for
        simple tests and combines the test's class name and a hash code for
        parameterised tests.

        :loggable: Yes

        .. versionadded:: 4.0.0

        '''

        if self.unique_name != self.display_name:
            return f'{type(self).__name__}_{self.hashcode}'
        else:
            return self.unique_name

    @property
    def current_environ(self):
        '''The programming environment that the regression test is currently
        executing with.

        This is set by the framework during the :func:`setup` phase.

        :type: :class:`reframe.core.environments.ProgEnvironment`.
        '''
        return self._current_environ

    @property
    def current_partition(self):
        '''The system partition the regression test is currently executing on.

        This is set by the framework during the :func:`setup` phase.

        :type: :class:`reframe.core.systems.SystemPartition`.
        '''
        return self._current_partition

    @property
    def current_system(self):
        '''The system the regression test is currently executing on.

        This is set by the framework during the initialization phase.

        :type: :class:`reframe.core.systems.System`.
        '''
        return rt.runtime().system

    @property
    def variant_num(self):
        '''The variant number of the test.

        This number should be treated as a unique ID representing a unique
        combination of the available parameter and fixture variants.

        :type: :class:`int`
        '''
        return getattr(self, '_rfm_variant_num', None)

    @property
    def param_variant(self):
        '''The point in the parameter space for the test.

        This can be seen as an index to the paraemter space representing a
        unique combination of the parameter values. This number is directly
        mapped from ``variant_num``.

        :type: :class:`int`
        '''
        return getattr(self, '_rfm_param_variant', None)

    @property
    def fixture_variant(self):
        '''The point in the fixture space for the test.

        This can be seen as an index to the fixture space representing a
        unique combination of the fixture variants. This number is directly
        mapped from ``variant_num``.

        :type: :class:`int`
        '''
        return getattr(self, '_rfm_fixt_variant', None)

    def set_var_default(self, name, value):
        '''Set the default value of a variable if variable is undefined.

        A variable is undefined if it is declared and required and no value is
        yet assigned to it.

        :param name: The name of the variable.
        :param value: The value to set the variable to.
        :raises ValueError: If the variable does not exist

        .. versionadded:: 3.10.1

        '''
        var_space = type(self).var_space
        if name not in var_space:
            raise ValueError(f'no such variable: {name!r}')

        if not hasattr(self, name):
            setattr(self, name, value)

    @loggable
    @property
    def perfvalues(self):
        '''The obtained performance values for this test.

        If the test is a performance test, this contains a read-only dictionary
        of the following form:

        .. code-block:: python

           {
               var: [value, ref, lower, upper, unit, result],
               ...
           }

        The ``var`` keys correspond to performance variables and are formed as
        ``<system>:<partition>:<perfvar_name>``. The ``value`` is the obtained
        performance value, the ``ref``, ``lower``, ``upper`` and ``unit`` are
        the same as defined in :attr:`reference`. The ``result`` is a ``pass``
        or ``fail`` string denoting whether the achieved performance for this
        variable is within bounds or not.

        :loggable: Yes

        .. versionadded:: 2.18

        .. versionchanged:: 3.11
           This property is now loggable.

        .. versionchanged:: 4.8
           The values of the dictionary are now lists (instead of tuples) and
           contain also the result of the check.

        '''
        return util.MappingView(self._perfvalues)

    @property
    def job(self):
        '''The job descriptor associated with this test.

        This is set by the framework during the :func:`setup` phase.

        :type: :class:`reframe.core.schedulers.Job`.
        '''
        return self._job

    @property
    def logger(self):
        '''A logger associated with this test.

        You can use this logger to log information for your test.
        '''
        return getlogger()

    @loggable
    @property
    def prefix(self):
        '''The prefix directory of the test.

        :type: :class:`str`.
        :loggable: Yes
        '''
        return self._rfm_prefix

    @loggable
    @property
    def stagedir(self):
        '''The stage directory of the test.

        This is set during the :func:`setup` phase.

        :type: :class:`str`.
        :loggable: Yes
        '''
        return self._stagedir

    @loggable
    @property
    def outputdir(self):
        '''The output directory of the test.

        This is set during the :func:`setup` phase.

        .. versionadded:: 2.13

        :type: :class:`str`.
        :loggable: Yes
        '''
        return self._outputdir

    @property
    @deferrable
    def stdout(self):
        '''The name of the file containing the standard output of the test.

        This is set during the :func:`setup` phase.

        This attribute is evaluated lazily, so it can by used inside sanity
        expressions.

        :type: :class:`str` or :class:`None` if a run job has not yet been
            created.
        '''
        return self.job.stdout if self.job else None

    @property
    @deferrable
    def stderr(self):
        '''The name of the file containing the standard error of the test.

        This is set during the :func:`setup` phase.

        This attribute is evaluated lazily, so it can by used inside sanity
        expressions.

        :type: :class:`str` or :class:`None` if a run job has not yet been
            created.
        '''
        return self.job.stderr if self.job else None

    @property
    def build_job(self):
        return self._build_job

    @property
    @deferrable
    def build_stdout(self):
        return self.build_job.stdout if self.build_job else None

    @property
    @deferrable
    def build_stderr(self):
        return self.build_job.stderr if self.build_job else None

    # Various properties useful only for logging

    @loggable_as('basename')
    @property
    def _basename(self):
        '''The test's class name, without any parameter suffixes.

        :loggable: Yes (logged as ``basename``)
        '''
        return type(self).__name__

    @loggable_as('system')
    @property
    def _system(self):
        '''The name of the test's :attr:`current_system`.

        :loggable: Yes (logged as ``system``)
        '''
        return self.current_system.name

    @loggable_as('sysenv')
    @property
    def _sysenv(self):
        '''The combination of the test's current system, partition and
        programming environment, in the form
        ``<system>:<partition>+<environ>``.

        :loggable: Yes (logged as ``sysenv``)
        '''
        if self.current_partition and self.current_environ:
            return (f'{self.current_system.name}:'
                    f'{self.current_partition.name}+'
                    f'{self.current_environ.name}')

    @loggable_as('filename')
    @property
    def _filename(self):
        '''The file where this test is defined.

        :loggable: Yes (logged as ``filename``)
        '''
        return inspect.getfile(type(self))

    @loggable_as('fixture')
    @property
    def _fixture(self):
        '''Whether this test is a fixture.

        :loggable: Yes (logged as ``fixture``)
        '''
        return self.is_fixture()

    def info(self):
        '''Provide live information for this test.

        This method is used by the front-end to print the status message
        during the test's execution. This function is also called to provide
        the message for the `check_info
        <config_reference.html#.logging[].handlers[].format>`__ logging
        attribute.
        By default, it returns a message reporting the test name, the current
        partition and the current programming environment that the test is
        currently executing on.

        .. versionadded:: 2.10

        :returns: a string with an informational message about this test

        .. note ::
           When overriding this method, you should pay extra attention on how
           you use the :class:`RegressionTest`'s attributes, because this
           method may be called at any point of the test's lifetime.
        '''

        ret = f'{self.display_name} /{self.hashcode}'
        if self.current_partition:
            ret += f' @{self.current_partition.fullname}'

        if self.current_environ:
            ret += f'+{self.current_environ.name}'

        return ret

    def is_local(self):
        '''Check if the test will execute locally.

        A test executes locally if the :attr:`local` attribute is set or if the
        current partition's scheduler does not support job submission.
        '''
        if self._current_partition is None:
            return self.local

        return self.local or self._current_partition.scheduler.is_local

    def is_fixture(self):
        '''Check if the test is a fixture.'''
        return getattr(self, '_rfm_is_fixture', False)

    def is_dry_run(self):
        '''Check if the test runs in dry-run mode.

        .. versionadded:: 4.1

        '''
        return self._rfm_dry_run

    def _resolve_fixtures(self):
        '''Resolve the fixture dependencies and inject the fixture handle.

        The fixture handle will point directly to the fixture object when the
        associated fixture uses a 'fork' action. However, when a fixture uses
        the 'join' action, the injected handle will point to a list with all
        the available fixture variants.
        '''

        current_part = self.current_partition.fullname
        current_env = self.current_environ.name

        # Get the declared and registered fixtures
        fixtures = type(self)._rfm_fixture_space
        registry = getattr(self, '_rfm_fixture_registry', None)

        # If this instance does not have a variant number, return
        if self.fixture_variant is None:
            return

        # Get the fixture variants required for this test variant.
        # This would retrieve the same information than when calling
        # ``type(self).get_variant_info(self.variant_num)['fixtures']``.
        target_fixt_variants = type(self).fixture_space[self.fixture_variant]

        for handle_name, f in fixtures.items():
            # Get the target variants for this fixture
            target_variants = target_fixt_variants[handle_name]

            # Prepare the getdep argumens based on the fixture's scope
            if f.scope == 'session':
                part = '*'
                environ = '*'
            elif f.scope == 'partition':
                part = None
                environ = '*'
            else:
                part = None
                environ = None

            # List to store all the targeted fixture variants
            deps = []

            # Scan the fixture registry and resolve the fixtures.
            # NOTE: The fixture registry can have multiple fixture instances
            # registered under the same fixture class. So the loop below must
            # also inspect the fixture data the instance was registered with.
            for fixt_name, fixt_data in registry[f.cls].items():
                if fixt_data.variables != f.variables:
                    continue
                elif f.scope != fixt_data.scope:
                    continue
                elif fixt_data.variant_num not in target_variants:
                    continue
                elif f.scope == 'partition':
                    if fixt_data.partitions[0] != current_part:
                        continue
                elif f.scope == 'environment':
                    if (fixt_data.environments[0] != current_env or
                        fixt_data.partitions[0] != current_part):
                        continue

                # Resolve the fixture
                deps.append(self.getdep(fixt_name, environ, part))

            if f.action == 'fork':
                # When using the fork action, a fixture handle can only have
                # a single fixture instance attached. This could only happen
                # if either any of the above ifs is buggy or if a fixture with
                # a fork action ever has more than one index per fork variant.
                # None of this can happen from user input, but this must stay
                # here to ensure the unit tests do not fail silently.
                if len(deps) > 1:
                    raise PipelineError(
                        f'fixture {handle_name!r} has more than one instances'
                    )

                deps = deps[0]

            # Inject the fixtures
            setattr(self, handle_name, deps)

    def _setup_paths(self):
        '''Setup the check's dynamic paths.'''
        self.logger.debug('Setting up test paths')
        try:
            runtime = rt.runtime()
            if runtime.get_option('general/0/stagedir_hashes'):
                test_name = self.short_name
            else:
                test_name = self.display_name.replace(' %', '%')

            self._stagedir = runtime.make_stagedir(
                self.current_system.name, self._current_partition.name,
                self._current_environ.name, test_name
            )
            if not self.is_dry_run():
                self._outputdir = runtime.make_outputdir(
                    self.current_system.name, self._current_partition.name,
                    self._current_environ.name, test_name
                )
        except OSError as e:
            raise PipelineError('failed to set up paths') from e

    def _create_job(self, job_type, force_local=False, **job_opts):
        '''Setup the job related to this check.'''

        if force_local:
            scheduler = getscheduler('local')()
            launcher = getlauncher('local')()
        else:
            scheduler = self._current_partition.scheduler
            launcher = self._current_partition.launcher_type()

        self.logger.debug(
            f'Setting up {type} job for test {self.name!r} '
            f'(scheduler: {scheduler.registered_name!r}, '
            f'launcher: {launcher.registered_name!r})'
        )

        if job_type == 'build':
            script_name = 'rfm_build.sh'
            job_name = f'rfm_build_{self.short_name}'
        elif job_type == 'run':
            script_name = 'rfm_job.sh'
            job_name = f'rfm_{self.short_name}'

        return Job.create(scheduler,
                          launcher,
                          name=job_name,
                          script_filename=script_name,
                          workdir=self._stagedir,
                          sched_access=self._current_partition.access,
                          **job_opts)

    def _setup_build_job(self, **job_opts):
        self._build_job = self._create_job(
            'build', self.local or self.build_locally, **job_opts
        )

    def _setup_run_job(self, **job_opts):
        self._job = self._create_job('run', self.local, **job_opts)

    def _setup_container_platform(self):
        try:
            self.container_platform.emit_prepare_commands(self.stagedir)
        except NotImplementedError:
            cplatf_name = self.current_partition.container_runtime
            if cplatf_name:
                try:
                    self.container_platform = ContainerPlatform.create_from(
                        cplatf_name, self.container_platform
                    )
                except ValueError:
                    pass

    @final
    def setup(self, partition, environ, **job_opts):
        '''The setup phase of the regression test pipeline.

        :arg partition: The system partition to set up this test for.
        :arg environ: The environment to set up this test for.
        :arg job_opts: Options to be passed through to the backend scheduler.
            When overriding this method users should always pass through
            ``job_opts`` to the base class method.
        :raises reframe.core.exceptions.ReframeError: In case of errors.

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''
        self._current_partition = partition
        self._current_environ = environ
        self._setup_paths()
        self._setup_build_job(**job_opts)
        self._setup_run_job(**job_opts)
        self._setup_container_platform()
        self._resolve_fixtures()

    def _mark_stagedir(self):
        (Path(self.stagedir) / '.rfm_mark').touch()

    def _requires_stagedir_contents(self):
        '''Return true if the contents of the stagedir need to be generated'''

        # Every time the stage directory is created a fresh mark is created.
        # Normally, this is wiped out before running the test, unless
        # `--dont-restage` is passed. In this case, we want to leave the
        # existing stagedir untouched.

        return not (Path(self.stagedir) / '.rfm_mark').exists()

    def _copy_to_stagedir(self, path):
        self.logger.debug(f'Copying {path} to stage directory')
        self.logger.debug(f'Symlinking files: {self.readonly_files}')
        try:
            osext.copytree_virtual(
                path, self._stagedir, self.readonly_files, dirs_exist_ok=True
            )
        except (OSError, ValueError, TypeError) as e:
            raise PipelineError('copying of files failed') from e
        else:
            self._mark_stagedir()

    def _clone_to_stagedir(self, **sourcesdir):
        url = sourcesdir.get('url')
        self.logger.debug(f'cloning url {url} into stage directory')
        sourcesdir['targetdir'] = self._stagedir
        sourcesdir.setdefault('timeout',
                              rt.runtime().get_option('general/0/git_timeout'))

        try:
            osext.git_clone(**sourcesdir)
        except (ValueError, TypeError, OSError) as e:
            raise PipelineError(
                f'failed to clone git repository: {url}'
            ) from e

        self._mark_stagedir()

    @final
    def compile(self):
        '''The compilation phase of the regression test pipeline.

        :raises reframe.core.exceptions.ReframeError: In case of errors.

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''

        # Copy the check's resources to the stage directory
        if self.sourcesdir:
            try:
                commonpath = os.path.commonpath([self.sourcesdir,
                                                 self.sourcepath])
            except (ValueError, TypeError):
                commonpath = None

            if commonpath:
                self.logger.warn(
                    f'sourcepath {self.sourcepath!r} is a subdirectory of '
                    f'sourcesdir {self.sourcesdir!r}, but it will be '
                    f'interpreted as relative to it'
                )

            if self._requires_stagedir_contents():
                if ((srcdir_extended := isinstance(self.sourcesdir, dict)) or
                    osext.is_url(self.sourcesdir)):
                    if not srcdir_extended:
                        self.sourcesdir = {'url': self.sourcesdir}

                    self._clone_to_stagedir(**self.sourcesdir)
                else:
                    self._copy_to_stagedir(os.path.join(self._rfm_prefix,
                                                        self.sourcesdir))

        # Set executable (only if hasn't been provided)
        if not hasattr(self, 'executable'):
            self.executable = os.path.join('.', self.unique_name)

        # Verify the sourcepath and determine the sourcepath in the stagedir
        if (os.path.isabs(self.sourcepath) or
                os.path.normpath(self.sourcepath).startswith('..')):
            raise PipelineError(
                'self.sourcepath is an absolute path or does not point to a '
                'subfolder or a file contained in self.sourcesdir: ' +
                self.sourcepath
            )

        staged_sourcepath = os.path.join(self._stagedir, self.sourcepath)
        if os.path.isdir(staged_sourcepath):
            if not self.build_system:
                # Try to guess the build system
                cmakelists = os.path.join(staged_sourcepath, 'CMakeLists.txt')
                configure_ac = os.path.join(staged_sourcepath, 'configure.ac')
                configure_in = os.path.join(staged_sourcepath, 'configure.in')
                if os.path.exists(cmakelists):
                    self.build_system = 'CMake'
                    self.build_system.builddir = 'rfm_build'
                elif (os.path.exists(configure_ac) or
                      os.path.exists(configure_in)):
                    self.build_system = 'Autotools'
                    self.build_system.builddir = 'rfm_build'
                else:
                    self.build_system = 'Make'

            self.build_system.srcdir = self.sourcepath
        else:
            if not self.build_system:
                self.build_system = 'SingleSource'

            self.build_system.srcfile = self.sourcepath
            self.build_system.executable = self.executable

        user_environ = Environment(self.unique_name,
                                   self.modules, self.env_vars.items())
        environs = [self._current_partition.local_env, self._current_environ,
                    user_environ, self._cdt_environ]
        self._build_job.time_limit = (
            self.build_time_limit or rt.runtime().get_option(
                f'systems/0/partitions/@{self.current_partition.name}'
                f'/time_limit')
        )
        # Get job options from managed resources and prepend them to
        # build_job_opts. We want any user supplied options to be able to
        # override those set by the framework.
        resources_opts = self._map_resources_to_jobopts()
        self._build_job.options = resources_opts + self._build_job.options
        with osext.change_dir(self._stagedir):
            # Prepare build job
            build_commands = [
                *self.prebuild_cmds,
                *self.build_system.emit_build_commands(self._current_environ),
                *self.postbuild_cmds
            ]
            try:
                self._build_job.prepare(
                    build_commands, environs,
                    self._current_partition.prepare_cmds,
                    login=rt.runtime().get_option('general/0/use_login_shell'),
                    trap_errors=True
                )
            except OSError as e:
                raise PipelineError('failed to prepare build job') from e

            if not self.is_dry_run():
                self._build_job.submit()

    @final
    def compile_wait(self):
        '''Wait for compilation phase to finish.

        .. versionadded:: 2.13

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''
        if self.is_dry_run():
            return

        self._build_job.wait()

        # We raise a BuildError when we an exit code and it is non zero
        if self._build_job.exitcode:
            raise BuildError(
                f'build job failed with exit code: {self._build_job.exitcode}'
            )

        with osext.change_dir(self._stagedir):
            self.build_system.post_build(self._build_job)

    @final
    def run(self):
        '''The run phase of the regression test pipeline.

        This call is non-blocking.
        It simply submits the job associated with this test and returns.

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''

        def _get_cp_env():
            '''Retrieve the container platform environment.'''
            try:
                cp_name = self.container_platform.name
                return self.current_partition.container_environs[cp_name]
            except KeyError:
                return None

        cp = self.container_platform
        if cp.image:
            # We replace executable and executable_opts in case of containers
            try:
                self.executable = cp.launch_command(self.stagedir)
                self.executable_opts = []
                prepare_container = cp.emit_prepare_commands(self.stagedir)
                if prepare_container:
                    self.prerun_cmds += prepare_container
            except NotImplementedError:
                raise PipelineError(
                    "no container runtime was configured; "
                    "consider setting the 'container_platform' test attribute "
                    "or the corresponding partition configuration setting"
                )

        self.job.num_tasks = self.num_tasks
        self.job.num_tasks_per_node = self.num_tasks_per_node
        self.job.num_tasks_per_core = self.num_tasks_per_core
        self.job.num_tasks_per_socket = self.num_tasks_per_socket
        self.job.num_cpus_per_task = self.num_cpus_per_task
        self.job.use_smt = self.use_multithreading
        self.job.time_limit = (self.time_limit or rt.runtime().get_option(
            f'systems/0/partitions/@{self.current_partition.name}/time_limit')
        )
        self.job.max_pending_time = self.max_pending_time
        self.job.exclusive_access = self.exclusive_access
        exec_cmd = [self.job.launcher.run_command(self.job),
                    self.executable, *self.executable_opts]

        if self.build_system:
            prepare_cmds = self.build_system.prepare_cmds()
        else:
            prepare_cmds = []

        commands = [
            *prepare_cmds,
            *self.prerun_cmds,
            ' '.join(exec_cmd).strip(),
            *self.postrun_cmds
        ]
        user_environ = Environment(self.unique_name,
                                   self.modules, self.env_vars.items())
        environs = [
            self._current_partition.local_env,
            self._current_environ,
            user_environ,
            self._cdt_environ
        ]
        if self.container_platform.image:
            cp_env = _get_cp_env()
            if cp_env:
                environs.insert(2, cp_env)

        # num_gpus_per_node is a managed resource
        if self.num_gpus_per_node:
            self.extra_resources.setdefault(
                '_rfm_gpu', {'num_gpus_per_node': self.num_gpus_per_node}
            )

        # Get job options from managed resources and prepend them to
        # job_opts. We want any user supplied options to be able to
        # override those set by the framework.
        resources_opts = self._map_resources_to_jobopts()
        self._job.options = resources_opts + self._job.options
        with osext.change_dir(self._stagedir):
            try:
                self.logger.debug('Generating the run script')
                self._job.prepare(
                    commands, environs,
                    self._current_partition.prepare_cmds,
                    rt.runtime().get_option('general/flex_alloc_strict'),
                    login=rt.runtime().get_option('general/0/use_login_shell'),
                    trap_errors=rt.runtime().get_option(
                        'general/0/trap_job_errors'
                    )
                )
            except OSError as e:
                raise PipelineError('failed to prepare run job') from e

            if not self.is_dry_run():
                self._job.submit()
                self.logger.debug(f'Spawned run job (id={self.job.jobid})')

        # Update num_tasks if test is flexible
        if self.job.sched_flex_alloc_nodes:
            self.num_tasks = self.job.num_tasks

    def _map_resources_to_jobopts(self):
        resources_opts = []
        # Combine all resources into one dictionary, where extra_resources
        # can overwrite _current_environ.resources
        combined_resources = {
            **self._current_environ.resources,
            **self.extra_resources
        }
        for r, v in combined_resources.items():
            resources_opts += self._current_partition.get_resource(r, **v)

        return resources_opts

    @final
    def compile_complete(self):
        '''Check if the build phase has completed.

        :returns: :class:`True` if the associated build job has finished,
            :class:`False` otherwise.

            If no job descriptor is yet associated with this test,
            :class:`True` is returned.
        :raises reframe.core.exceptions.ReframeError: In case of errors.

        '''
        if not self._build_job or self.is_dry_run():
            return True

        return self._build_job.finished()

    @final
    def run_complete(self):
        '''Check if the run phase has completed.

        :returns: :class:`True` if the associated job has finished,
            :class:`False` otherwise.

            If no job descriptor is yet associated with this test,
            :class:`True` is returned.
        :raises reframe.core.exceptions.ReframeError: In case of errors.

        .. warning::
           You may not override this method directly unless you are in
           special test. See `here
           <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
           more details.


           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''
        if not self._job or self.is_dry_run():
            return True

        return self._job.finished()

    @final
    def run_wait(self):
        '''Wait for the run phase of this test to finish.

        :raises reframe.core.exceptions.ReframeError: In case of errors.

        .. warning::
           You may not override this method directly unless you are in
           special test. See `here
           <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
           more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''
        if self.is_dry_run():
            return

        self._job.wait()

    @final
    def sanity(self):
        self.check_sanity()

    @final
    def performance(self):
        try:
            self.check_performance()
        except PerformanceError:
            if self.strict_check:
                raise

    @final
    def check_sanity(self):
        '''The sanity checking phase of the regression test pipeline.

        :raises reframe.core.exceptions.SanityError: If the sanity check fails.
        :raises reframe.core.exceptions.ReframeSyntaxError: If the sanity
            function cannot be resolved due to ambiguous syntax.

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly is no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''

        if hasattr(self, '_rfm_sanity'):
            # Using more than one type of syntax to set the sanity patterns is
            # not allowed. We can only make this check here, because
            # `sanity_patterns` can be set anywhere in the test before this
            # point.
            if hasattr(self, 'sanity_patterns'):
                raise ReframeError(
                    "you may not use simultaneously 'sanity_patterns' "
                    "and '@sanity_function' in a test"
                )

            self.sanity_patterns = self._rfm_sanity()

        if rt.runtime().get_option('general/0/trap_job_errors'):
            sanity_patterns = [
                sn.assert_eq(self.job.exitcode, 0,
                             msg='job exited with exit code {0}')
            ]
            if hasattr(self, 'sanity_patterns'):
                sanity_patterns.append(self.sanity_patterns)

            self.sanity_patterns = sn.all(sanity_patterns)
        elif not hasattr(self, 'sanity_patterns'):
            raise SanityError('sanity_patterns not set')

        if self.is_dry_run():
            return

        with osext.change_dir(self._stagedir):
            try:
                expected, message = self.__rfm_xfail_sanity__()
                success = sn.evaluate(self.sanity_patterns)
            except SanityError:
                if not expected:
                    raise
                else:
                    raise ExpectedFailureError(message)
            else:
                if expected:
                    raise UnexpectedSuccessError(message)

                if not success:
                    raise SanityError('<unknown>')

    def is_performance_check(self):
        '''Return :obj:`True` if the test is a performance test.'''
        return self.perf_variables or hasattr(self, 'perf_patterns')

    def _resolve_reference(self):
        '''Determine the reference tuple for this test'''

        if isinstance(self.reference, ScopedDict):
            return self.reference

        if not self.reference.index:
            ret = self.reference
        else:
            try:
                ret = {
                    f'{self.current_partition.fullname}': self.reference[self]
                }
            except KeyError as err:
                getlogger().debug(f'reference look up: key `{err}` not found: '
                                  'no reference will be set')
                ret = {}

        return ScopedDict(ret)

    @final
    def check_performance(self):
        '''The performance checking phase of the regression test pipeline.

        :raises reframe.core.exceptions.SanityError: If the performance check
            fails.

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''

        if not self.is_performance_check():
            return

        perf_patterns = getattr(self, 'perf_patterns', None)
        if perf_patterns is not None and self.perf_variables:
            # We can only make this check here, because variables can be set
            # anywhere in the test before this point.
            raise ReframeError(
                "you may not use simultaneously 'perf_patterns' and "
                "'perf_variables' in a test"
            )

        reference = self._resolve_reference()

        # Convert `perf_patterns` to `perf_variables`
        if perf_patterns:
            for var, expr in self.perf_patterns.items():
                # Retrieve the unit from the reference tuple
                key = f'{self._current_partition.fullname}:{var}'
                try:
                    ref = reference[key]
                    if isinstance(ref, _XFailReference):
                        unit = ref.data[3]
                    else:
                        unit = ref[3]

                    if unit is None:
                        unit = ''
                except KeyError:
                    if self.require_reference:
                        raise PerformanceError(
                            f'no reference value found for '
                            f'performance variable {var!r} on '
                            f'system {self._current_partition.fullname!r}'
                        ) from None

                    unit = ''

                self.perf_variables[var] = sn.make_performance_function(expr,
                                                                        unit)

        # Evaluate the performance function and retrieve the metrics
        xfailures = {}
        with osext.change_dir(self._stagedir):
            for var, expr in self.perf_variables.items():
                try:
                    value = expr.evaluate() if not self.is_dry_run() else None
                    unit = expr.unit
                except Exception as e:
                    getlogger().warning(
                        f'skipping evaluation of performance variable '
                        f'{var!r}: {e}'
                    )
                    continue

                key = f'{self._current_partition.fullname}:{var}'
                try:
                    ref = reference[key]
                    if isinstance(ref, _XFailReference):
                        xfailures[var] = ref.message
                        ref = ref.data

                    # If units are also provided in the reference, raise
                    # a warning if they match with the units provided by
                    # the performance function.
                    if len(ref) == 4:
                        if ref[3] != unit:
                            getlogger().warning(
                                f'reference unit for the '
                                f'performance variable {var!r} '
                                f'does not match the unit specified '
                                f'in the performance function ({unit!r}): '
                                f'{unit!r} will be used'
                            )

                        # Pop the unit from the ref tuple (redundant)
                        ref = ref[:3]
                except KeyError:
                    if self.require_reference:
                        raise PerformanceError(
                            f'no reference value found for '
                            f'performance variable {var!r} on '
                            f'system {self._current_partition.fullname!r}'
                        ) from None

                    ref = (0, None, None)

                self._perfvalues[var] = [value, *ref, unit, None]

        if self.is_dry_run():
            return

        class _PerfErrorBuilder:
            '''Manage the different types of performance errors'''

            def __init__(self):
                self._messages = {}
                self._total_messages = 0

            def _fmtperf(self, tag, val, unit, ref, low_thres, high_thres):
                lower, upper = sn.reference_bounds(ref, low_thres, high_thres)
                return (f'{tag}={val} {unit}, expected {ref} '
                        f'(l={lower}, u={upper})')

            def _add_error(self, kind, msg):
                self._messages.setdefault(kind, [])
                self._messages[kind].append(msg)
                self._total_messages += 1

            def add_fail(self, tag, val, unit, ref, low_thr, high_thr):
                msg = self._fmtperf(tag, val, unit, ref, low_thr, high_thr)
                self._add_error('fail', msg)

            def add_xfail(self, reason):
                self._add_error('xfail', reason)

            def add_xpass(self, tag, val, unit, ref, low_thr, high_thr):
                msg = self._fmtperf(tag, val, unit, ref, low_thr, high_thr)
                self._add_error('xpass', msg)

            def raise_error(self):
                '''Raise the right error based on collected data'''

                if 'fail' in self._messages:
                    raise PerformanceError(str(self))
                elif 'xpass' in self._messages:
                    raise UnexpectedSuccessError(str(self))
                elif 'xfail' in self._messages:
                    msg = ', '.join(self._messages['xfail'])
                    raise ExpectedFailureError(msg)

            def __str__(self):
                def _fmt_errors(errlist, indent=''):
                    indent += 2*' '
                    ret = ''
                    if len(errlist) > 1:
                        ret += f'\n{indent}'

                    ret += f'\n{indent}'.join(errlist)
                    return ret

                indent = 6*' '
                delim = f'\n{indent}' if self._total_messages > 1 else ''
                ret = ''
                for state, errlist in self._messages.items():
                    if state == 'fail':
                        ret += delim + 'failed to meet reference(s): '
                        ret += _fmt_errors(errlist, indent)
                    elif state == 'xpass':
                        ret += delim + 'reference(s) met unexpectedly: '
                        ret += _fmt_errors(errlist, indent)

                return ret

        # Check the performance variables against their references.
        errors = _PerfErrorBuilder()
        for var, reftuple in self._perfvalues.items():
            val, ref, low_thres, high_thres, unit, _ = reftuple

            # Verify that val is a number
            if not isinstance(val, numbers.Number):
                raise SanityError(
                    f'the value extracted for performance variable '
                    f'{var!r} is not a number: {val}'
                )

            try:
                sn.evaluate(
                    sn.assert_reference(val, ref, low_thres, high_thres)
                )
            except SanityError:
                if var in xfailures:
                    errors.add_xfail(xfailures[var])
                    self._perfvalues[var][-1] = 'xfail'
                else:
                    errors.add_fail(var, val, unit, ref, low_thres, high_thres)
                    self._perfvalues[var][-1] = 'fail'
            else:
                if var in xfailures:
                    errors.add_xpass(var, val, unit, ref,
                                     low_thres, high_thres)
                    self._perfvalues[var][-1] = 'xpass'
                else:
                    self._perfvalues[var][-1] = 'pass'

        errors.raise_error()

    def _copy_job_files(self, job, dst):
        if job is None:
            return

        stdout = os.path.join(self._stagedir, job.stdout)
        stderr = os.path.join(self._stagedir, job.stderr)
        script = os.path.join(self._stagedir, job.script_filename)
        shutil.copy(stdout, dst)
        shutil.copy(stderr, dst)
        shutil.copy(script, dst)

    def _copy_to_outputdir(self):
        '''Copy check's interesting files to the output directory.'''
        self.logger.debug('Copying test files to output directory')
        self._copy_job_files(self._job, self.outputdir)
        self._copy_job_files(self._build_job, self.outputdir)

        with osext.change_dir(self.stagedir):
            # Copy files specified by the user, but expand any glob patterns
            keep_files = itertools.chain(
                *(glob.iglob(f) for f in self.keep_files)
            )
            for f in keep_files:
                f = os.path.abspath(f)
                if os.path.isdir(f):
                    # We need to keep the directory structure when copying
                    # over to outputdir
                    dst = os.path.join(
                        self.outputdir, os.path.relpath(f, self.stagedir)
                    )
                    shutil.copytree(f, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(f, self.outputdir)

    @final
    def cleanup(self, remove_files=False):
        '''The cleanup phase of the regression test pipeline.

        :arg remove_files: If :class:`True`, the stage directory associated
            with this test will be removed.

        .. warning::

           .. versionchanged:: 3.0
              You may not override this method directly unless you are in
              special test. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

           .. versionchanged:: 3.4
              Overriding this method directly in no longer allowed. See `here
              <migration_2_to_3.html#force-override-a-pipeline-method>`__ for
              more details.

        '''
        if self.is_dry_run():
            return

        aliased = os.path.samefile(self._stagedir, self._outputdir)
        if aliased:
            self.logger.debug(
                'outputdir and stagedir are the same; copying skipped'
            )
        else:
            self._copy_to_outputdir()

        if remove_files:
            self.logger.debug('Removing stage directory')
            osext.rmtree(self._stagedir)

    # Dependency API

    def user_deps(self):
        return util.SequenceView(self._userdeps)

    def depends_on(self, target, how=None, *args, **kwargs):
        '''Add a dependency to another test.

        :arg target: The name of the test that this one will depend on.
        :arg how: A callable that defines how the test cases of this test
            depend on the the test cases of the target test.
            This callable should accept two arguments:

            - The source test case (i.e., a test case of this test)
              represented as a two-element tuple containing the names of the
              partition and the environment of the current test case.
            - Test destination test case (i.e., a test case of the target
              test) represented as a two-element tuple containing the names of
              the partition and the environment of the current target test
              case.

            It should return :class:`True` if a dependency between the source
            and destination test cases exists, :class:`False` otherwise.

            This function will be called multiple times by the framework when
            the test DAG is constructed, in order to determine the
            connectivity of the two tests.

            In the following example, this test depends on ``T1`` when their
            partitions match, otherwise their test cases are independent.

            .. code-block:: python

                def by_part(src, dst):
                    p0, _ = src
                    p1, _  = dst
                    return p0 == p1

                self.depends_on('T0', how=by_part)

            The framework offers already a set of predefined relations between
            the test cases of inter-dependent tests. See the
            :mod:`reframe.utility.udeps` for more details.

            The default ``how`` function is
            :func:`reframe.utility.udeps.by_case`, where test cases on
            different partitions and environments are independent.

        .. seealso::
           - :doc:`dependencies`
           - :ref:`test-case-deps-management`



        .. versionadded:: 2.21

        .. versionchanged:: 3.3
           Dependencies between test cases from different partitions are now
           allowed. The ``how`` argument now accepts a callable.

         .. deprecated:: 3.3
            Passing an integer to the ``how`` argument as well as using the
            ``subdeps`` argument is deprecated.

        .. versionchanged:: 4.0.0
           Passing an integer to the ``how`` argument is no longer supported.

        '''
        if not isinstance(target, str):
            raise TypeError("target argument must be of type: `str'")

        if how is None:
            how = udeps.by_case

        if not callable(how):
            raise TypeError("'how' argument must be callable")

        self._userdeps.append((target, how))

    def getdep(self, target, environ=None, part=None):
        '''Retrieve the test case of a target dependency.

        :arg target: The name of the target dependency to be retrieved.
        :arg environ: The name of the programming environment that will be
            used to retrieve the test case of the target test. If ``None``,
            :attr:`RegressionTest.current_environ` will be used.

        .. versionadded:: 2.21

        .. versionchanged:: 3.8.0
           Setting ``environ`` or ``part`` to ``'*'`` will skip the match
           check on the environment and partition, respectively.

        '''
        if self.current_environ is None:
            raise DependencyError(
                'cannot resolve dependencies before the setup phase'
            )

        if environ is None:
            environ = self.current_environ.name

        if part is None:
            part = self.current_partition.name

        if self._case is None or self._case() is None:
            raise DependencyError('no test case is associated with this test')

        for d in self._case().deps:
            mask = int(d.check.unique_name == target)
            mask |= (int(d.partition.name == part) | int(part == '*')) << 1
            mask |= (int(d.environ.name == environ) | int(environ == '*')) << 2
            if mask == 7:
                return d.check

        raise DependencyError(f'could not resolve dependency to ({target!r}, '
                              f'{part!r}, {environ!r})')

    def skip(self, msg=None):
        '''Skip test.

        :arg msg: A message explaining why the test wasag skipped.

        .. versionadded:: 3.5.1
        '''
        raise SkipTestError(msg)

    def skip_if(self, cond, msg=None):
        '''Skip test if condition is true.

        :arg cond: The condition to check for skipping the test.
        :arg msg: A message explaining why the test was skipped.

        .. versionadded:: 3.5.1
        '''
        if cond:
            self.skip(msg)

    def skip_if_no_procinfo(self, msg=None):
        '''Skip test if no processor topology information is available.

        This method has effect only if called after the ``setup`` stage.

        :arg msg: A message explaining why the test was skipped.
            If not specified, a default message will be used.

        .. versionadded:: 3.9.1
        '''
        if not self.current_partition:
            return

        proc = self.current_partition.processor
        pname = self.current_partition.fullname
        if msg is None:
            msg = f'no topology information found for partition {pname!r}'

        self.skip_if(not proc.info, msg)

    def __str__(self):
        return f'{self.unique_name} [{self.display_name}]'

    def __eq__(self, other):
        if not isinstance(other, RegressionTest):
            return NotImplemented

        return self.unique_name == other.unique_name

    def __hash__(self):
        return hash(self.unique_name)

    def __rfm_json_decode__(self, json):
        # 'tags' are decoded as list, so we convert them to a set
        self.tags = set(json['tags'])

    def __rfm_xfail_sanity__(self):
        return False, ''


class RunOnlyRegressionTest(RegressionTest, special=True):
    '''Base class for run-only regression tests.

    This class is also directly available under the top-level :mod:`reframe`
    module.
    '''

    _rfm_regression_class_kind = _RFM_TEST_KIND_RUN

    def setup(self, partition, environ, **job_opts):
        '''The setup stage of the regression test pipeline.

        Similar to the :func:`RegressionTest.setup`, except that no build job
        is created for this test.
        '''
        self._current_partition = partition
        self._current_environ = environ
        self._setup_paths()
        self._setup_run_job(**job_opts)
        self._setup_container_platform()
        self._resolve_fixtures()

    def compile(self):
        '''The compilation phase of the regression test pipeline.

        This is a no-op for this type of test.
        '''

    def compile_wait(self):
        '''Wait for compilation phase to finish.

        This is a no-op for this type of test.
        '''

    def run(self):
        '''The run phase of the regression test pipeline.

        The resources of the test are copied to the stage directory and the
        rest of execution is delegated to the :func:`RegressionTest.run()`.
        '''
        if self.sourcesdir and self._requires_stagedir_contents():
            if ((srcdir_extended := isinstance(self.sourcesdir, dict)) or
                osext.is_url(self.sourcesdir)):
                if not srcdir_extended:
                    self.sourcesdir = {'url': self.sourcesdir}

                self._clone_to_stagedir(**self.sourcesdir)
            else:
                self._copy_to_stagedir(os.path.join(self._rfm_prefix,
                                                    self.sourcesdir))

        super().run()


class CompileOnlyRegressionTest(RegressionTest, special=True):
    '''Base class for compile-only regression tests.

    These tests are by default local and will skip the run phase of the
    regression test pipeline.

    The standard output and standard error of the test will be set to those of
    the compilation stage.

    Compile-only tests do not need to define a sanity checking function, since
    the compile stage will always fail if the compilation fails.
    However, if a sanity function is defined, it will be used to validate the
    test.

    This class is also directly available under the top-level :mod:`reframe`
    module.

    .. versionchanged:: 4.6

       Compile-only tests do not require an explicit sanity checking function.

    '''

    _rfm_regression_class_kind = _RFM_TEST_KIND_COMPILE

    def setup(self, partition, environ, **job_opts):
        '''The setup stage of the regression test pipeline.

        Similar to the :func:`RegressionTest.setup`, except that no run job
        is created for this test.
        '''
        # No need to setup the job for compile-only checks
        self._current_partition = partition
        self._current_environ = environ
        self._setup_paths()
        self._setup_build_job(**job_opts)
        self._setup_container_platform()
        self._resolve_fixtures()

    @property
    @deferrable
    def stdout(self):
        return self.build_job.stdout if self.build_job else None

    @property
    @deferrable
    def stderr(self):
        return self.build_job.stderr if self.build_job else None

    def run(self):
        '''The run stage of the regression test pipeline.

        Implemented as no-op.
        '''

    def run_wait(self):
        '''Wait for this test to finish.

        Implemented as no-op
        '''

    def check_sanity(self):
        # If no sanity function is defined, then use an identity expression
        if (not hasattr(self, '_rfm_sanity') and
            not hasattr(self, 'sanity_patterns')):
            self.sanity_patterns = sn.assert_true(1)

        super().check_sanity()
