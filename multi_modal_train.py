import os
import time

import multi_modal_trainer
import utils.gpu

if __name__ == '__main__':
    trainer_module = multi_modal_trainer.Trainer()
    trainer_module.train()
    time.sleep(60)
