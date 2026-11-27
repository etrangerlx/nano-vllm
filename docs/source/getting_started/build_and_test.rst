.. _build_and_test:

Build and Test
==============

This guide describes how to build vLLM from source for different target
devices, how the execution device is selected at runtime, and how to run the
operator-level and end-to-end tests.

.. _build_from_source_devices:

Build from source
-----------------

vLLM ships optimized compute kernels for two target devices: CUDA GPUs
(default) and CPUs. The target device is selected **at build time** with the
:code:`VLLM_TARGET_DEVICE` environment variable. Accepted values are
:code:`cuda` (default) and :code:`cpu`.

CUDA build (default)
^^^^^^^^^^^^^^^^^^^^

The CUDA build requires a GPU with compute capability 7.0 or higher and the
CUDA toolkit (11.0 -- 11.8). See :ref:`installation instructions
<installation>` for the prerequisites. Build the kernels in place:

.. code-block:: console

    $ python setup.py build_ext --inplace  # This may take 5-10 minutes.

or install the package in editable mode:

.. code-block:: console

    $ pip install -e .  # This may take 5-10 minutes.

CPU build
^^^^^^^^^

The CPU build does not require a GPU or the CUDA toolkit -- only a C++
compiler with OpenMP support. It compiles the kernel backends
(:code:`csrc/cpu/*_cpu.cpp`) with the :code:`-DVLLM_CPU_OPS` and
:code:`-fopenmp` flags:

.. code-block:: console

    $ VLLM_TARGET_DEVICE=cpu python setup.py build_ext --inplace  # This may take 5-10 minutes.

or install the package in editable mode:

.. code-block:: console

    $ VLLM_TARGET_DEVICE=cpu pip install -e .

The build produces five kernel modules inside the :code:`vllm/` source
directory: :code:`cache_ops`, :code:`attention_ops`,
:code:`pos_encoding_ops`, :code:`layernorm_ops`, and
:code:`activation_ops` (as shared libraries, e.g.,
:code:`vllm/cache_ops.cpython-*.so`).

.. note::
    When the project directory is imported directly (e.g., the current
    working directory is the project root), the in-place built kernels are
    used instead of an existing (CUDA) installation in site-packages.

.. _runtime_device_selection:

Runtime device selection
------------------------

The device used at runtime is controlled by the :code:`VLLM_DEVICE`
environment variable. The resolution order is:

#. :code:`VLLM_DEVICE` (runtime switch, e.g., :code:`cuda` or :code:`cpu`);
#. :code:`VLLM_TARGET_DEVICE` (the build-time switch, so a CPU build
   defaults to CPU execution);
#. :code:`cuda` (default).

To run the offline inference example on CPU with a CPU build:

.. code-block:: console

    $ # Make sure the project root takes precedence over site-packages.
    $ PYTHONPATH=/path/to/vllm VLLM_DEVICE=cpu python examples/offline_inference.py

Without :code:`VLLM_DEVICE=cpu` (and with a CUDA build and a compatible
GPU), the same example runs on the GPU:

.. code-block:: console

    $ python examples/offline_inference.py

.. _operator_tests:

Testing
-------

Operator-level tests
^^^^^^^^^^^^^^^^^^^^

The kernel implementations are tested against reference torch
implementations by ``tests/kernels/test_cpu_ops.py``. It covers all five
kernel modules (cache, attention, positional encoding, layer normalization,
and activation ops) across float, half, and bfloat16 dtypes. Run it from the
project root:

.. code-block:: console

    $ python tests/kernels/test_cpu_ops.py

.. important::
    **Import path pitfall.** When running a script directly (e.g.,
    ``python tests/kernels/test_cpu_ops.py``), Python puts the *script's
    directory* -- not the project root -- at the front of ``sys.path``. An
    existing vLLM installation in site-packages may then shadow the local
    source tree, and the test would exercise the site-packages build instead
    of the local one. Run from the project root with ``PYTHONPATH=.``
    (or set ``PYTHONPATH=/path/to/vllm``) to make sure the local build is
    imported first:

    .. code-block:: console

        $ PYTHONPATH=. python tests/kernels/test_cpu_ops.py

End-to-end inference test
^^^^^^^^^^^^^^^^^^^^^^^^^

``examples/offline_inference.py`` runs full-model batched inference with the
OPT-125M model and is the quickest end-to-end check of a build. On CPU:

.. code-block:: console

    $ PYTHONPATH=. VLLM_DEVICE=cpu python examples/offline_inference.py

On CUDA (default):

.. code-block:: console

    $ python examples/offline_inference.py

Both variants print the prompt and generated text for each request, e.g.:

.. code-block:: none

    Prompt: 'Hello, my name is', Generated text: ' Mike, and I am a newbie to this forum.'
    Prompt: 'The president of the United States is', Generated text: ' ...'
    Prompt: 'The capital of France is', Generated text: ' ...'
    Prompt: 'The future of AI is', Generated text: ' ...'
