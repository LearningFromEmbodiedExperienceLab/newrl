"""Register built-in experiment presets.

Experiment modules construct command dataclasses such as ``TrainConfig`` and
store them in the ``exp`` group. Import this package to register core
experiments. Keep task factories in ``newrl.tasks`` and algorithm configs in
``newrl.algos``.
"""
