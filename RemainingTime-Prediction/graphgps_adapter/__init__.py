"""PGTNet on an unmodified, pinned GraphGPS (SPEC "PGTNet and GraphGPS").

Importing this package registers, through GraphGPS's registries and without
copying files into GraphGPS: the config options and `build_config`
(config.py), the 'PyG-EVENTLOG' dataset loader (eventlog_dataset.py), the
two PGTNet edge encoders (edge_encoders.py) and the 'pgtnet' train mode
(train.py).
"""
import graphgps  # noqa: F401  (registers GraphGPS's own modules first)

from graphgps_adapter import config, edge_encoders, eventlog_dataset, train  # noqa: F401
