import os
import numpy as np
import pynvml

def gpu_selector(gpu_to_use=None, number_of_gpus=1):
    """
    Returns
    -------
    list(int)
        A list of GPU(s) device(s) to use
    """
    pynvml.nvmlInit()
    if gpu_to_use is None:
        deviceCount = pynvml.nvmlDeviceGetCount()
        number_of_gpus = min(number_of_gpus, deviceCount)
        print(f"Auto selecting {number_of_gpus} GPU(s) from exising {deviceCount} GPU(s)")
        list_of_gpus = np.argsort([pynvml.nvmlDeviceGetMemoryInfo(handle).free for handle in
                                   [pynvml.nvmlDeviceGetHandleByIndex(gpu_id) for gpu_id in range(deviceCount)]])[
                       -number_of_gpus:][::-1]
        print(f"Using GPU(s): {list_of_gpus}")
        os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(str(x) for x in list_of_gpus[:number_of_gpus])
        return list_of_gpus
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_to_use)
        return [gpu_to_use]