"""One generic PyG dataset for the PGTNet graphs of any log, registered with
GraphGPS as the loader of format 'PyG-EVENTLOG'.

It replaces PGTNet's 20 per-log classes (scripts/GTeventlogHandler.py) and
their branches in scripts/master_loader.py. The dataset joins the train,
val and test graphs of results_per_log/<log>/pgtnet/ (as GraphGPS's
`join_dataset_splits`), keeping only the training graphs of
`cfg.pgtnet.train_set` (chunking.select_train_rows); val and test are never
subset. The rest of the loader is GraphGPS's `load_dataset_master` after its
dataset switch: task preprocessing, positional-encoding statistics, the
standard split.
"""
import json
import logging
import os.path as osp
import time
from functools import partial

from graphgps.loader.split_generator import prepare_splits, set_dataset_splits
from graphgps.transform.posenc_stats import compute_posenc_stats
from graphgps.transform.task_preprocessing import task_specific_preprocessing
from graphgps.transform.transforms import pre_transform_in_memory
from torch_geometric.data import InMemoryDataset
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import loader_dict, register_loader

from chunking import select_train_rows
from rt_encoding.pgtnet_graphs import SPLITS, load_split

FORMAT = 'PyG-EVENTLOG'


class EventLogDataset(InMemoryDataset):
    """Train (subset), val and test graphs of one log in one dataset.

    Parameters
    ----------
    log_dir : str
        results_per_log/<log_name>.
    train_set : str
        "full" or "chunk{i}of{k}".

    Attributes
    ----------
    split_idxs : list of 3 lists
        Indices of the train, val and test graphs.
    train_set_info : dict
        The info of chunking.select_train_rows.
    """

    def __init__(self, log_dir, train_set='full'):
        super().__init__(None)
        enc_dir = osp.join(log_dir, 'pgtnet')
        with open(osp.join(enc_dir, 'train_row_case_ids.json')) as f:
            rows, self.train_set_info = select_train_rows(log_dir, train_set, json.load(f))
        graphs = {split: load_split(enc_dir, split) for split in SPLITS}
        train = [graphs['train'][i] for i in rows]
        n1, n2, n3 = len(train), len(graphs['val']), len(graphs['test'])
        self.data, self.slices = self.collate(train + graphs['val'] + graphs['test'])
        self.split_idxs = [list(range(n1)), list(range(n1, n1 + n2)),
                           list(range(n1 + n2, n1 + n2 + n3))]


# The post-processing is copied from graphgps/loader/master_loader.py
# (load_dataset_master, after its dataset switch).
@register_loader('pgtnet_eventlog')
def load_eventlog(format, name, dataset_dir):
    if format != FORMAT:
        return None
    dataset = EventLogDataset(osp.join(dataset_dir, name), cfg.pgtnet.train_set)

    pre_transform_in_memory(dataset, partial(task_specific_preprocessing, cfg=cfg))

    # Precompute necessary statistics for positional encodings.
    pe_enabled_list = []
    for key, pecfg in cfg.items():
        if key.startswith('posenc_') and pecfg.enable:
            pe_name = key.split('_', 1)[1]
            pe_enabled_list.append(pe_name)
            if hasattr(pecfg, 'kernel'):
                # Generate kernel times if functional snippet is set.
                if pecfg.kernel.times_func:
                    pecfg.kernel.times = list(eval(pecfg.kernel.times_func))
                logging.info(f"Parsed {pe_name} PE kernel times / steps: "
                             f"{pecfg.kernel.times}")
    if pe_enabled_list:
        start = time.perf_counter()
        logging.info(f"Precomputing Positional Encoding statistics: "
                     f"{pe_enabled_list} for all graphs...")
        # Estimate directedness based on 10 graphs to save time.
        is_undirected = all(d.is_undirected() for d in dataset[:10])
        logging.info(f"  ...estimated to be undirected: {is_undirected}")
        pre_transform_in_memory(dataset,
                                partial(compute_posenc_stats,
                                        pe_types=pe_enabled_list,
                                        is_undirected=is_undirected,
                                        cfg=cfg),
                                show_progress=True)
        logging.info(f"Done! Took {time.perf_counter() - start:.2f}s")

    # Set standard dataset train/val/test splits
    set_dataset_splits(dataset, dataset.split_idxs)
    delattr(dataset, 'split_idxs')
    prepare_splits(dataset)
    return dataset


# GraphGym asks every registered loader in turn; GraphGPS's master loader
# raises on dataset ids it does not know, so it must come after this one.
loader_dict['custom_master_loader'] = loader_dict.pop('custom_master_loader')
