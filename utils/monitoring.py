import os
import time
#import neptune.new as neptune
import wandb

import utils.distributed

# Experiment-tracking destinations. Configure per-user via environment variables
# so that no personal account details are hard-coded in the repository.
WANDB_ENTITY = os.environ.get('WANDB_ENTITY')
NEPTUNE_PROJECT = os.environ.get('NEPTUNE_PROJECT', 'GNN')


def exclude_paths(path):
    path = path.split(os.sep)
    invalid_paths = {
        'wandb', 'neptune', 'archive', 'artifacts', 
        'checkpoints', 'embedding', '.git', 'logs', 
        'classification_results', 'cna_output_analysis', 
        'visualization_graphs_features', 'visualization_graphs_features_fixed', 
        'saved_checkpoints', 'runs', 'visualization_cell_cluster_overlay_fixed', 
        'cpath', '.vscode', 'bgrl_classification_results', 'bgrl_classification_results_fixed',
        }
    invalid = len(set(path).intersection(invalid_paths)) > 0
    return invalid


class Monitoring:

    def __init__(self, config, project_name='HE-GNN'):
        self.wandb, self.neptune = None, None
        if not utils.distributed.is_main_process():
            return None

        name = config['job_name']
        if 'fold_number' in config and config['fold_number'] is not None:
            name += f"_{config['fold_number']}"
        name += f"_seed{config['seed']}"

        self.neptune = None
        if 'neptune' in config and config['neptune']:
            self.neptune = neptune.init(name=name, project=NEPTUNE_PROJECT, source_files='**/*.py')

        self.wandb = None
        if config['wandb']:
            self.wandb = wandb
            wandb.init(project=project_name, config=config, group=config['job_name'], name=name, entity=WANDB_ENTITY, reinit=True)
            print('done with wandb init', flush=True)
            if 'wandb_log_code' not in os.environ or os.environ['wandb_log_code'] == 'True':
                wandb.run.log_code('.', exclude_fn=exclude_paths)
            print('done with wandb log code', flush=True)

        self.tags(config["tags"])

    def get_run_name(self):
        if self.wandb:
            return self.wandb.run.name
        return None

    def save_file(self, file):
        if self.wandb:
            self.wandb.save(file)

    def save_df(self, df, key='predictions', step=None):
        if self.wandb:
            table = self.wandb.Table(dataframe=df)
            self.wandb.log({key: table}, step=step)

    def tags(self, tags):
        if not self.wandb:
            return
        if tags is None:
            return
        if not isinstance(tags, tuple):
            tags = tuple(tags)
        self.wandb.run.tags += tags

    def log(self, metrics, step=None):
        if not utils.distributed.is_main_process():
            return

        if self.wandb:
            self.wandb.log(metrics, step=step)

        for k, v in metrics.items():
            if self.neptune:
                self.neptune[k].log(v)
