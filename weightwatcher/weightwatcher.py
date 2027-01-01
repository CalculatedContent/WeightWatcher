# Copyright 2018 Calculation Consulting [calculationconsulting.com]
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import sys, os, re, io
import glob, json
import traceback
import tempfile

#from deprecated import deprecated
import inspect

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
#from sklearn.decomposition import TruncatedSVD

from copy import deepcopy
import importlib
import numbers
from collections.abc import Mapping
import hashlib

import safetensors
from safetensors import safe_open


#
# this is use to allow editing in Eclipse but also
# building on the commend line
# see: https://stackoverflow.com/questions/14132789/relative-imports-for-the-billionth-time
#

from .RMT_Util import *
from .constants import *
from .WW_powerlaw import *
from . import remove_traps as remove_traps_ops
from .model_average import get_summary as summarize_details, resolve_model_average
from .compute_trace import trace_event


# WW_NAME moved to constants.py

# Configure logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(WW_NAME) 
logger.setLevel(logging.WARNING)


mpl_logger = logging.getLogger("matplotlib")
mpl_logger.setLevel(logging.WARNING)


def _powerlaw_packages(value):
    """Normalize scalar and ordered estimator inputs without mutating the caller."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError("Invalid pl_package. Use a one-dimensional array of estimator names.")
        value = value.tolist()
    if (not isinstance(value, (list, tuple)) or not value
            or not all(isinstance(pkg, str) for pkg in value)
            or len(set(value)) != len(value)):
        raise ValueError("Invalid pl_package. Use one name or a nonempty sequence of distinct estimator names.")
    return tuple(value)


def _add_fit_columns(layer, package, fields, prefix):
    """Keep historical names or replace the solver namespace with the requested prefix."""
    for key, value in fields.items():
        if prefix:
            if key.startswith(package + "_"):
                key = key[len(package) + 1:]
            layer.add_column(key, value, prefix=prefix)
        else:
            layer.add_column(key, value)


def _add_alpha_metrics(layer, log_spectral_norm, prefix):
    """Compute only the exponent-dependent metrics for this fit."""
    if getattr(layer, prefix + "status", None) == FAILED or not np.isfinite(log_spectral_norm):
        weighted = log_norm = np.nan
    else:
        alpha = getattr(layer, prefix + "alpha")
        weighted = alpha * log_spectral_norm
        log_norm = np.log10(np.sum([ev ** alpha for ev in layer.evals]))
    layer.add_column(METRICS.ALPHA_WEIGHTED, weighted, prefix=prefix)
    layer.add_column(METRICS.LOG_ALPHA_NORM, log_norm, prefix=prefix)


def _is_empty_string(value):
    return value is None or (isinstance(value, str) and len(value.strip()) == 0)


def _vector_thresholds(thresholds):
    """Validate per-side entropy cutoffs before fitting any layers."""
    if thresholds is None:
        return {}
    if not isinstance(thresholds, Mapping) or any(
            side not in ('u', 'v') or isinstance(value, bool)
            or not isinstance(value, numbers.Real) or not np.isfinite(value) or value < 0
            for side, value in thresholds.items()):
        raise ValueError("vector_entropy_thresholds must map 'u' and/or 'v' to finite nonnegative values")
    return dict(thresholds)


def _mode_entropy(vector):
    """Keep SVD roundoff from filling histogram bins for a constant magnitude."""
    magnitude = np.abs(vector)
    if np.ptp(magnitude) <= 32 * np.finfo(magnitude.dtype).eps * magnitude.max():
        return 0.0
    return discrete_entropy(vector)



def main():
    """
    Weight Watcher
    """
    print("WeightWatcher command line support coming later. https://calculationconsulting.com")


# TODO: make all these methods abstract
# can't do this until all the class methods are implemented and tested

class FrameworkLayer:
    """Base class for all classes that wrap the layer from each Framework and Format
    Each FrameworkLayer is specifically typed to make it easier to manage the different and growing
    """
    
    def __init__(self, layer, layer_id, name, longname="", weights=None, bias=None, 
                 the_type = LAYER_TYPE.UNKNOWN, skipped=False, framework=FRAMEWORK.UNKNOWN, 
                 channels=CHANNELS.UNKNOWN, plot_id=None, has_bias=False, lazy=False):
        
        self.lazy = lazy
        self.layer = layer
        self.layer_id = layer_id
        
        # read weights and biases
        self.name = name
        self.longname =  longname
        self.the_type = the_type
        self.skipped = skipped
        self.framework = framework
        self.channels = channels
        self.has_bias = has_bias
        
        
        if plot_id is None:
            self.plot_id = f"{layer_id}"
        else:
            self.plot_id = plot_id
            
            
        if self.name is None and hasattr(self.layer, 'name'):
            self.name = self.layer.name
        elif self.name is None:
            self.name = str(self.layer)
            self.name = re.sub(r'\(.*', '', self.name)
            
        if _is_empty_string(self.longname) and hasattr(self.layer, 'longname') and not _is_empty_string(self.layer.longname):
            self.longname = self.layer.longname
        elif _is_empty_string(self.longname):
            self.longname = self.name
            
            
    def layer_type(self, layer):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE"""
        
        the_type = LAYER_TYPE.UNKNOWN
        typestr = (str(type(layer))).lower()     
          
            
        return the_type
    
    
    @staticmethod
    def get_layer_iterator(model):
        """should return an interator over the layer, that builds the subclass object"""
        pass

    #@abc.abstractmethod:=
    def has_biases(self):
        return self.has_bias
    
    #@abc.abstractmethod:
    def get_weights_and_biases(self):
        """   return has_weights, weights, has_biases, biases  """
        pass

    #@abc.abstractmethod:
    def replace_layer_weights(self, W, B=None):
        pass

    
    

class KerasLayer(FrameworkLayer):

    
    def __init__(self, layer, layer_id, name=None, longname = None):

        the_type = self.layer_type(layer)
        channels = CHANNELS.FIRST
        FrameworkLayer.__init__(self, layer, layer_id, name, longname=longname, the_type=the_type, 
                                framework=FRAMEWORK.KERAS, channels=channels)

    
    def layer_type(self, layer):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE
        This can detect basic Keras  classes by type, and will try to infer the type otherwise. """
    

        
        the_type = LAYER_TYPE.UNKNOWN
        typestr = (str(type(layer))).lower()     
        
        # Keras TF 2.x types
        if isinstance(layer, keras.layers.Dense) or 'dense' in typestr:
           the_type = LAYER_TYPE.DENSE
           
        elif isinstance(layer, keras.layers.Conv1D)  or  'conv1d' in typestr:               
           the_type = LAYER_TYPE.CONV1D
        
        elif isinstance(layer, keras.layers.Conv2D) or 'conv2d' in typestr:             
           the_type = LAYER_TYPE.CONV2D
        #
        # elif isinstance(layer, keras.layers.Bidirectional) or 'bidirectional' in typestr:             
        #    the_type = LAYER_TYPE.BIDIRECTIONAL       
        #

                           
        elif isinstance(layer, keras.layers.Flatten) or 'flatten' in typestr:
           the_type = LAYER_TYPE.FLATTENED
           
        elif isinstance(layer, keras.layers.Embedding) or 'embedding' in typestr:
           the_type = LAYER_TYPE.EMBEDDING
           
        elif isinstance(layer, tf.keras.layers.LayerNormalization) or 'layernorn' in typestr:
           the_type = LAYER_TYPE.NORM
           
        return the_type
        

 
    def has_biases(self):
        return hasattr(self.layer, 'use_bias') and self.layer.use_bias is True

        #return self.layer.use_bias is True
    
         
    def get_weights_and_biases(self):
        """extract the original weights (as a tensor) for the layer, and biases for the layer, if present
        
        these wil be set in the enclosing WWLayer
        """
         
        has_weights, has_biases = False, False
        weights, biases = None, None
                   
        w = self.layer.get_weights()
        
        if self.the_type==LAYER_TYPE.CONV2D:
            weights = w[0]
            biases = None
            has_weights = True
        elif self.the_type==LAYER_TYPE.CONV1D:
            weights = w[0]
            biases = None
            has_weights = True
        elif self.the_type==LAYER_TYPE.EMBEDDING:
            weights = w[0]
            biases = None
            has_weights = True
        elif self.the_type==LAYER_TYPE.DENSE:
            weights = w[0]
            has_weights = True
            if self.has_biases():
                biases = w[1]
                has_biases = True
                
                
       ### BIDIRECTIONAL added as a hack not fuly tested
       # A bidirectional model has 4 distinct matrices,
       # each one would need to be treated as a different layer in keras
       # 
#        elif self.the_type==LAYER_TYPE.BIDIRECTIONAL:
#             weights = [w[0], w[1], w[3], w[4]]
#             has_weights = True
#             has_biases = False
##             if self.has_biases():
##                biases = [w[2], w[6]]
##                has_biases = True
#             
        else: 
            logger.info("keras layer: {} {}  type {} not found ".format(self.layer.name,str(self.layer),str(self.the_type)))
    
        return has_weights, weights, has_biases, biases  


    # warningL may not work for BIDIRECTIONAL
    def replace_layer_weights(self, W, B=None):
        """My not work,, see https://stackoverflow.com/questions/51354186/how-to-update-weights-manually-with-keras"""
        if self.has_biases() and B is not None:
            W = [W, B]
        self.layer.set_weights(W)
            
            
    @staticmethod
    def get_layer_iterator(model, start_id=0):
        """ start_id is 0 for back compatbility"""
        layer_id = start_id
        def layer_iter_():
            def traverse_(layer):
                "not recursive, just iterate over all submodules if present"
                nonlocal layer_id 
                if not hasattr(layer, 'submodules') or len(layer.submodules)==0:
                    keras_layer = KerasLayer(layer, layer_id)
                    layer_id += 1
                    yield keras_layer
                else:                        
                    for sublayer in layer.submodules:
                        keras_layer = KerasLayer(sublayer, layer_id)
                        layer_id += 1
                        yield keras_layer
            for layer in model.layers:
                yield from traverse_(layer)

        return layer_iter_() 
    

      
class PyTorchLayer(FrameworkLayer):
    
    def __init__(self, layer, layer_id, name=None, longname = None):
        
        the_type = self.layer_type(layer)
        channels = CHANNELS.LAST
        FrameworkLayer.__init__(self, layer, layer_id, name, longname=longname, the_type=the_type, 
                                framework=FRAMEWORK.PYTORCH, channels=channels)

        if name is None and not _is_empty_string(self.longname):
            self.name = self.longname.split('.')[-1]
    
    def layer_type(self, layer):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE
        This can detect basic  PyTorch classes by type, and will try to infer the type otherwise. """
        
        the_type = LAYER_TYPE.UNKNOWN
        typestr = (str(type(layer))).lower()     
         
        if isinstance(layer, torch.nn.Linear) or 'linear' in typestr:
             the_type = LAYER_TYPE.DENSE
             
        elif isinstance(layer, torch.nn.Conv1d) or  'conv1d' in typestr:
             the_type = LAYER_TYPE.CONV1D
         
        elif isinstance(layer, torch.nn.Conv2d) or 'conv2d' in typestr:
             the_type = LAYER_TYPE.CONV2D
             
        elif isinstance(layer, torch.nn.Embedding) or 'embedding' in typestr:
             the_type = LAYER_TYPE.EMBEDDING
         
        elif  'norm' in str(type(layer)).lower() :
             the_type = LAYER_TYPE.NORM

           
        return the_type
        
        
    def has_biases(self):
        return hasattr(self.layer, 'bias') and self.layer.bias is not None and self.layer.bias.data is not None
    
    def get_weights_and_biases(self):
        """extract the original weights (as a tensor) for the layer, and biases for the layer, if present
        
        expects self.layer to be set   
        """
         
        has_weights, has_biases = False, False
        weights, biases = None, None
        
        if hasattr(self.layer, 'weight'): 
            #w = [np.array(self.layer.weight.data.clone().cpu())]
            w = [torch_T_to_np(self.layer.weight.data)]
            
            if self.the_type==LAYER_TYPE.CONV2D:
                weights = w[0]
                biases = None
                has_weights = True
            elif self.the_type==LAYER_TYPE.CONV1D:
                weights = w[0]
                biases = None
                has_weights = True
            elif self.the_type==LAYER_TYPE.EMBEDDING:
                weights = w[0]
                biases = None
                has_weights = True
            elif self.the_type==LAYER_TYPE.DENSE:
                weights = w[0]
                has_weights = True
                
                biases = None
                has_biases = False
                if self.has_biases():
                    #biases = self.layer.bias.data.clone().cpu()
                    #biases = biases.detach().numpy()
                    biases = torch_T_to_np(self.layer.bias.data)            
                    has_biases = True

                
            elif self.the_type not in [LAYER_TYPE.NORM]: 
                logger.info("pytorch layer: {}  type {} not found ".format(str(self.layer),str(self.the_type)))
            else:
                pass           
        
        return has_weights, weights, has_biases, biases  
    
    
    def replace_layer_weights(self, W, B=None):
        weight_dtype = self.layer.weight.data.dtype
        weight_device = self.layer.weight.data.device
        self.layer.weight.data = torch.from_numpy(W).to(device=weight_device, dtype=weight_dtype)
        if self.has_biases() and B is not None:
            bias_dtype = self.layer.bias.data.dtype
            bias_device = self.layer.bias.data.device
            self.layer.bias.data = torch.from_numpy(B).to(device=bias_device, dtype=bias_dtype)
        
        
    
    @staticmethod
    def get_layer_iterator(model,start_id=0):
        """ start_id is 0 for back compatbility"""
        def layer_iter_():
            #for layer in model.modules():
            layer_id = start_id
            for longname, layer in model.named_modules():
                if not _is_empty_string(longname) and (not hasattr(layer, 'longname') or _is_empty_string(layer.longname)):
                    setattr(layer, 'longname', longname)
                pytorch_layer = PyTorchLayer(layer, layer_id, longname=longname)  
                if _is_empty_string(pytorch_layer.longname) and not _is_empty_string(longname):
                    pytorch_layer.longname = longname
                layer_id += 1 
                yield pytorch_layer                 
        return layer_iter_()     
    
    
      
        


class PyStateDictLayer(FrameworkLayer):  
    """Similar to the PyTorch iterator, but the layer ids may be different"""
    
    def __init__(self, model, layer_id, name):
            
        self.model = model  # model_state_dict
        self.layer = name

        the_type = self.layer_type(self.layer)
        FrameworkLayer.__init__(self, name, layer_id, name, longname=name, the_type=the_type, 
                                framework=FRAMEWORK.PYSTATEDICT, channels=CHANNELS.LAST) 
        
        
    def has_biases(self):
        bias_key = self.layer + '.bias'
        if bias_key in self.model:
            return True
        return False
    
  
    def layer_type(self, layer):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE"""
        
        the_type = LAYER_TYPE.UNKNOWN
          
        has_weights, weights, has_biases, biases = self.get_weights_and_biases()
        
        if len(weights)<2:
            pass
        elif len(weights.shape)==2:
            the_type = LAYER_TYPE.DENSE
        elif len(weights.shape)==4:
            the_type = LAYER_TYPE.CONV2D
        
        return the_type
    

    
    @staticmethod                  
    def get_layer_iterator(model_state_dict, start_id=1, layer_map=None, include_moe_experts=False):
        
        from copy import deepcopy
        """model is just a dict, but we need the name of the dict
        
        start_id = 0 is NOT ok since all counting starts at 1 for this layer
        
        layer_map = ordered list of keys (layer names in the file)"""
                        
        def layer_iter_(model_state_dict, layer_map):
            layer_id = start_id 
            
            if layer_map is None or len(layer_map)==0:
               layer_map = model_state_dict.keys()
               
            has_weight = any(key.endswith(".weight") for key in layer_map)
            if not has_weight:
                # A packed-only shard has raw tensor keys, not layer prefixes.
                layer_names = [f"{x}.weight" for x in layer_map if f"{x}.weight" in model_state_dict]
            else:
                layer_names = layer_map
                 
            for key in layer_names:
                
                # Check if the key corresponds to a weight matrix
                if key.endswith('.weight'):
                    # Extract the weight matrix and layer name
                    weights = model_state_dict[key]
                    layer_name = key[:-len('.weight')]
                    # Check if the layer has a bias vector
                    bias_key = layer_name + '.bias'
                    if bias_key in model_state_dict:
                        biases = model_state_dict[bias_key]
                    else:
                        biases = None
            
                    if type(weights)==torch.Tensor:
                        """We want to store data in float16, not 32"""
                        weights = torch_T_to_np(weights.data)
                        if biases is not None:
                            biases = torch_T_to_np(biases.data)
            
                        
                    # we may need to change this, set valid later
                    # because we want al the layers for describe
                    if weights is not None:
                        the_layer = PyStateDictLayer(model_state_dict, layer_id, layer_name)

                        layer_id += 1 # because we always start at 1 , we increment this after, not before
                        yield the_layer

            if include_moe_experts:
                yield from model_state_dict.moe_layers(layer_map, layer_id)

        return layer_iter_(model_state_dict, layer_map)
    
    
    def get_weights_and_biases(self):
        """   return has_weights, weights, has_biases, biases  """
        
        model_state_dict = self.model
        weight_key = self.layer+'.weight'
        bias_key = self.layer+'.bias'

        weights = model_state_dict[weight_key]
        biases = None
        if self.has_biases():
            biases = model_state_dict[bias_key]

        if type(weights)==torch.Tensor:
            weights = torch_T_to_np(weights.data)
            if self.has_biases():
                biases = torch_T_to_np(biases.data)
                
                    
        return True, weights, self.has_biases(), biases
    
    
    def replace_layer_weights(self, W, B=None):
        """ replace weights and biases in the underlying layer
        
        expects to replace with torch arrays
        """
        
        model_state_dict = self.model
        weight_key = self.layer+'.weight'
        bias_key = self.layer + '.bias'
        
        model_state_dict[weight_key] = torch.from_numpy(W)
        if self.has_biases() and B is not None:
            model_state_dict[bias_key] = torch.from_numpy(B)
        
        return 

        
      
class SafeTensorProjection(FrameworkLayer):
    """A dense projection read from a safetensors tensor or one expert slice."""

    def __init__(self, layer_id, key, tensor_slice, shape, expert_id=None):
        name = key if expert_id is None else f"{key}.expert_{expert_id:03d}"
        super().__init__(key, layer_id, name, longname=name, the_type=LAYER_TYPE.DENSE,
                         framework=FRAMEWORK.PYSTATEDICT, channels=CHANNELS.LAST, lazy=True)
        self.tensor_slice = tensor_slice
        self.expert_id = expert_id
        self.M, self.N = sorted(shape)
        self.rf = 1
        self.has_weights = True

    def get_weights_and_biases(self):
        weights = self.tensor_slice[:] if self.expert_id is None else self.tensor_slice[self.expert_id]
        return True, torch_T_to_np(weights), False, None

    def replace_layer_weights(self, W, B=None):
        raise NotImplementedError("Safetensors expert projections are read-only")


class PyStateDictDir(PyStateDictLayer):
    """Class that reads a list of pyStateDict .bin files (or .safetensors) 
    specified by the directory
    
       Expect formats:  pytorch_model.#.bin | model.#.safetensors
       
       i.e:
           pytorch_model.00001-of-00014.bin
           pytorch_model.00002-of-00014.bin
            ...
       
        and/or
       
           model.00001-of-00014.safetensors
           model.00002-of-00014.safetensors
            ...
            
        If the directory contains both, will selectively pick the safetensors first
        
        This will replace apply_watcher_to_pytorch_bins...
        
        Note: this is only used as a static class
        
    """

    
    @staticmethod
    def get_layer_map(fileglob): 
                
        # safetensors keys are stored in sort order, not layer order, so we need the ordering
        # so we either need to 
        # - read a custom layer_map file for each safetensors file, or
        # - embed the mapping in the safetensors metadata 
        # - read the huggingface model.safetensors.index.json file


        # Assumes there is 1 filename
        layer_map = []

        layer_map_filename = None
        # Only replace the extension. The model directory may contain "safetensors".
        prefix = fileglob.rsplit("safetensors", 1)[0]
        filenames = glob.glob(prefix + "layer_map")
        if len(filenames)==1:
            layer_map_filename = filenames[0]
        elif len(filenames)>1:
            logger.warning(f"More than 1  layer_map_filename found! {filenames}")
            
        weight_map = []
        weight_map_filename = None
        filenames = glob.glob(prefix + ".safetensors.index.json")
        if len(filenames)==1:
            weight_map_filename = filenames[0]
        elif len(filenames)>1:
            logger.warning(f"More than 1  weight_map_filename found! {filenames}")
            

        # read layer map if found, otherwise ignore
        if layer_map_filename is not None and os.path.exists(layer_map_filename):
            logger.info(f"loading layer_map {layer_map_filename}")
            
            with open(layer_map_filename, 'r') as f:
                layer_map = [line.strip() for line in f]
                
            if len(layer_map) == 0:
                logger.critical(f"no layers found in {layer_map_filename}")
                
        elif weight_map_filename is not None and  os.path.exists(weight_map_filename):
            logger.info(f"loading weight_map {weight_map_filename}")
            
            with open(weight_map_filename, 'r') as f:
                data = json.load(f)
                weight_map = data['weight_map']
                files = np.unique([x for x in weight_map.values()])
                for file in files:
                    for k, v in weight_map.items():
                        if v == file:
                            layer_map.append(k)
                
        # read layer map if found, otherwise ignore
        elif layer_map_filename is not None and os.path.exists(layer_map_filename):
            logger.info(f"loading layer_map {layer_map_filename}")
            
            with open(layer_map_filename, 'r') as f:
                layer_map = [line.strip() for line in f]
                
            if len(layer_map) == 0:
                logger.critical(f"no layers found in {layer_map_filename}")
        else:
            # TODO just ignore state, buld as it goes
            logger.info(f"loading {layer_map_filename} not found, ignoring")
            
        return layer_map

    
    @staticmethod
    def read_safetensor_state_dict(state_dict_filename):
        """Reads the entire state dict into memory
        
        NOT USED YET """
        state_dict = {}
        with safe_open(state_dict_filename, framework="pt", device='cpu') as f:
            for layer_name in f.keys():
                state_dict[layer_name] = f.get_tensor(layer_name)
        return state_dict
        

    
    
    @staticmethod
    def get_layer_iterator(model_dir, start_id=1, layer_map=None, include_moe_experts=False):
        # TODO:  if layer_map is set, use this ordered
        # TODO:  find layer in the list of layers provided, skip if layer not found
        #        notice: we could use layer_map from the other model
        #        need to skip layers if found

        if os.path.isfile(model_dir) and os.fspath(model_dir).endswith(".safetensors"):
            return PyStateDictLayer.get_layer_iterator(
                SafeTensorDict(glob.escape(os.fspath(model_dir))), start_id=start_id,
                layer_map=layer_map, include_moe_experts=include_moe_experts)
        logger.debug(f"Building layer for {model_dir}")
        if not os.path.exists(model_dir) or not os.path.isdir(model_dir):
            logger.fatal(f"Directory {model_dir} not found")    
            
        format, fileglob  = WeightWatcher.infer_model_file_format(model_dir)  

        if format not in [MODEL_FILE_FORMATS.SAFETENSORS, MODEL_FILE_FORMATS.PYTORCH]:
             logger.fatal(f"Unknown or unsupporteed model format {format}" )    
    
        
        def layer_iter_(fileglob, layer_map=None):
            # Track the number of layers already yielded
            num_layers_yielded = 0
            current_start_id = start_id  # Create a copy of start_id
                        
            if layer_map is None and format==MODEL_FILE_FORMATS.SAFETENSORS:    
                logger.info(f"Reading layer map from {fileglob}") 
                layer_map = PyStateDictDir.get_layer_map(fileglob)
            else:
                logger.info(f"Using specified layer map")
                            
            # loop over stat dict files in sort order
            
            # TODO: open all safetensors files at once
            # access layers as requested from map 
            
            if (layer_map is not None and len(layer_map)>0) and format==MODEL_FILE_FORMATS.SAFETENSORS:
                fileglob = f"{model_dir}/*model*safetensors"
                safetensors_dict = SafeTensorDict(fileglob)
                            
                current_start_id += num_layers_yielded 
                sub_layer_iter = PyStateDictLayer.get_layer_iterator(
                    safetensors_dict, start_id=current_start_id, layer_map=layer_map,
                    include_moe_experts=include_moe_experts)
                for layer in sub_layer_iter:
                    num_layers_yielded += 1  # Increment the counter
                    yield layer
                        
            
            elif (layer_map is None or len(layer_map)==0) and format==MODEL_FILE_FORMATS.SAFETENSORS:
                filenames = sorted(glob.glob(fileglob))
                next_expert_id = start_id
                for state_dict_filename in filenames:
                    logger.info(f"loading {state_dict_filename}")
                    state_dict = SafeTensorDict(state_dict_filename)
                    # Keep the existing ordinary IDs across all shards.
                    current_start_id += num_layers_yielded
                    for layer in PyStateDictLayer.get_layer_iterator(state_dict, start_id=current_start_id):
                        num_layers_yielded += 1
                        next_expert_id = layer.layer_id + 1
                        yield layer
                if include_moe_experts:
                    # Reopen one shard at a time, without retaining every file handle.
                    for filename in filenames:
                        state_dict = SafeTensorDict(filename)
                        for layer in state_dict.moe_layers(state_dict.keys(), next_expert_id):
                            next_expert_id += 1
                            yield layer
                        
            else:  # format is PYTORCH BIN 
                fileglob = f"{model_dir}/*model*bin"
                for state_dict_filename in sorted(glob.glob(fileglob)):
                    logger.info(f"loading {state_dict_filename}")
                    
                    # is this correct ?
                    state_dict = torch.load(state_dict_filename, map_location=torch.device('cpu'))
                    logger.info(f"Read pytorch model bin file: {state_dict_filename}, len={len(state_dict)}")
                    
                     # Yield individual layers
                    current_start_id += num_layers_yielded
                    sub_layer_iter = PyStateDictLayer.get_layer_iterator(state_dict, start_id = current_start_id)
                    for layer in sub_layer_iter:
                        num_layers_yielded += 1  # Increment the counter
                        yield layer
                                                            
            
            # for state_dict_filename in sorted(glob.glob(fileglob)):
            #     logger.info(f"loading {state_dict_filename}")
            #
            #     if format==MODEL_FILE_FORMATS.SAFETENSORS:
            #         from safetensors import safe_open
            #
            #         #state_dict = {k: f.get_tensor(k) for k in safe_open(state_dict_filename, framework="pt", device='cpu').keys()}
            #         state_dict = {}
            #         with safe_open(state_dict_filename, framework="pt", device='cpu') as f:
            #             if layer_map is not None and len(layer_map)>0:
            #                 if not set(f.keys()).issubset(not compatble set(layer_map)):
            #                     logger.critical(f"safetensors file has keys not found in the layer_map!")
            #                 else:
            #                     for layer_name in f.keys():
            #                         state_dict[layer_name] = f.get_tensor(layer_name)
            #             #else:
            #                # 
            #
            #         logger.debug(f"Read safetensors: {state_dict_filename}, len={len(state_dict)}")
            #
            #     else:
            #         state_dict = torch.load(state_dict_filename, map_location=torch.device('cpu'))
            #         logger.debug(f"Read pytorch model bin file: {state_dict_filename}, len={len(state_dict)}")
            #
            #     # Update the start_id based on the number of layers already yielded
            #     current_start_id += num_layers_yielded
            #
            #     # Yield individual layers
            #     sub_layer_iter = PyStateDictLayer.get_layer_iterator(state_dict, current_start_id)
            #     for layer in sub_layer_iter:
            #         num_layers_yielded += 1  # Increment the counter
            #         yield layer
                                                             
        return layer_iter_(fileglob, layer_map=layer_map)
    
         
    
      
class WWFlatFile(FrameworkLayer):
    """Helper class to support layers directly from pyTorch StateDict
        
      Currently only supports DENSE layers: need to update
      
      initializer reads we logger.info(f"CReating CONFIG {config['layers'][3}")ights and bias file directly from disk
      
      would like to adapt to pystatedict to read off file
      we should let the user specify, and then it will create the temp files automatically ?
                
    """
    
    def __init__(self, layer_id, config, layer_config):
        self.config = config
        weights_dir =  config['weights_dir']
        
        self.layer_config = layer_config
        self.layer_id = int(layer_id)
        
        # read weights and biases
        name = layer_config['name']
        longname = layer_config['longname']
        the_type = LAYER_TYPE.UNKNOWN
                
        self.weights = None
        self.weightfile = layer_config['weightfile']
        self.weightfile = os.path.join(weights_dir, self.weightfile)
        self.has_weights = True

        self.bias = None
        self.biasfile = None
        self.has_bias = False
        if layer_config['biasfile']:
            self.biasfile = layer_config['biasfile']
            self.biasfile = os.path.join(weights_dir, self.biasfile)
            self.has_bias = True
        
        str_type = layer_config['type']
        the_type = WeightWatcher.layer_type_from_str(str_type)
          
        dims = layer_config['dims']
        dims = json.loads(dims)
        if the_type in [LAYER_TYPE.DENSE, LAYER_TYPE.NORM, LAYER_TYPE.CONV1D]:
            self.N = np.max(dims)
            self.M = np.min(dims)
            self.rf = 1
            self.dims = dims
            self.weight_dims = dims
            self.skipped = False
        elif the_type in [LAYER_TYPE.CONV2D]:
            # assume channel is not switched
            self.N = np.max(dims[0:2])
            self.M = np.min(dims[0:2])
            self.rf = dims[2]*dims[3]
            self.dims = dims
            self.weight_dims = dims
            self.skipped = False
        else:
            self.skipped = True
            logger.fatal
            (f"Sorry, WWFlatFile only supports DENSE and NORM layers currently, not {str_type}")
        
        
        FrameworkLayer.__init__(self, layer_config, int(layer_id), name, longname=longname, weights=None, bias=None, the_type=the_type, 
                                framework=FRAMEWORK.WW_FLATFILES, channels=CHANNELS.LAST, has_bias=self.has_bias, lazy=True)
        
        return 
    
    
    def lazy_load_weights_and_biases(self):
        """load the weights and biases from the flat files"""

        if self.weights is None:
            logger.info(f"Loading weights from {self.weightfile}")
            self.weights = np.load(self.weightfile)
            if self.has_bias:
                logger.info(f"Loading biases from {self.biasfile}")
                self.bias = np.load(self.biasfile) 
            return
               

    @staticmethod
    def layer_type(weights):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE
        This can detect basic  PyTorch classes by type, and will try to infer the type otherwise. """

        the_type = LAYER_TYPE.UNKNOWN
        if len(weights.shape)==1:
            the_type = LAYER_TYPE.NORM
        elif len(weights.shape)==2:
            the_type = LAYER_TYPE.DENSE
        elif len(weights.shape)==4:
            the_type = LAYER_TYPE.CONV2D
        
        return the_type
    
    @staticmethod
    def layer_type_as_str(weights):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE as a STRING
        This can detect basic  PyTorch classes by type, and will try to infer the type otherwise. """

        the_type = UNKNOWN
        if len(weights.shape)==1:
            the_type = NORM
        elif len(weights.shape)==2:
            the_type = DENSE
        elif len(weights.shape)==4:
            the_type = CONV2D
        
        return the_type
    
    
    
    def get_weights_and_biases(self):
        """   return has_weights, weights, has_biases, biases  """
        self.lazy_load_weights_and_biases()
        return self.has_weights, self.weights, self.has_bias, self.bias


    @staticmethod
    def get_layer_iterator(config, start_id=0):
        def layer_iter_():
            weights_dir =  config['weights_dir']
            logger.debug(f"iterating over layers in {weights_dir}")
            for layer_id, layer_config in config['layers'].items():
                layer_id = int(layer_id)+start_id
                py_layer = WWFlatFile(layer_id, config, layer_config)
                yield py_layer            
        return layer_iter_()   
    
        



class ONNXLayer(FrameworkLayer):
    """Helper class to support ONNX layers
    
    Turns out the op_type is option, so we have to 
    infers the layer_ type from the dimension of the weights 
        [a,b,c,d]  ->  CONV2D 
        [a,b]  ->  DENSE 
                
    Warning: this has not been tested in some time
    """
    
    def __init__(self, model, inode, node):
        
        self.model = model
        self.dims = node.dims     

        self.layer = node
        self.layer_id = inode
        self.name = node.name
        
       
        longname = self.name
            
        the_type = self.layer_type(self.dims)
        channels = CHANNELS.LAST
        FrameworkLayer.__init__(self, self.layer, self.layer_id, self.name, longname=longname, the_type=the_type, 
                                framework=FRAMEWORK.ONNX, channels=channels)     

    
    def set_weights(self, W):
        logger.fatal("Sorry set_weights not yet available for ONNX models")
         
    def get_weights(self):
        """ get the weights from the ONNX graph"""
        W= None
        
        idx = self.layer_id
        node_weights = [self.model.graph.initializer[idx]][0]
        
        if node_weights is not None:
            import onnx
            W = onnx.numpy_helper.to_array(node_weights)       
        
        return W

    def get_weights_and_biases(self):
        """extract the original weights (as a tensor) for the layer, and biases for the layer, if present
        
         Hacked together right now for issue #233
        """
        
        W =  self.get_weights()
        return True, W, False, None
    

    def layer_type(self, dims):
        """Given a framework layer, determine the weightwatcher LAYER_TYPE
        This can detect basic  PyTorch classes by type, and will try to infer the type otherwise. """
        
        the_type = LAYER_TYPE.UNKNOWN
        
        if len(self.dims) == 4:
            the_type = LAYER_TYPE.CONV2D
        elif len(self.dims) == 2:
            the_type = LAYER_TYPE.DENSE
        else:
            logger.debug("Unsupported ONNX Layer, dims = {}".format(self.dims))
                
        return the_type

        
            
    def replace_layer_weights(self, W, B=None):
        
        self.set_weights(W)
        if B is not None:
            logger.fatal("dont know hownto set Bias on ONNX models, stopping")


    @staticmethod
    def get_layer_iterator(model):
        def layer_iter_():
            for inode, node in enumerate(model.graph.initializer):
                yield ONNXLayer(model, inode, node)             
        return layer_iter_() 

    
        
        
class WWLayer:
    """WW wrapper layer to Keras and PyTorch Layer layer objects
       Uses python metaprogramming to add result columns for the final details dataframe"""
       
    def __init__(self, framework_layer, layer_id=-1, skipped=False, make_weights=True, params=None):
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        self.framework_layer = framework_layer
        self.layer_id = layer_id  
        self.skipped = skipped
        self.is_make_weights = make_weights
        self.params = params

        
        self.plot_id = framework_layer.plot_id
        self.name = framework_layer.name
        self.longname = framework_layer.longname


        
        self.the_type = framework_layer.the_type
        self.framework = framework_layer.framework      
        self.channels = framework_layer.channels
        
        self.fft = False

        # original weights (tensor) and biases
        self.has_weights = False
        self.weights = None
  
        self.has_biases = False
        self.biases = None
        
        # extracted weight matrices
        self.num_W = 0
        self.Wmats = []

        self.N = 0
        self.M = 0
        self.num_components = self.M  # default for full SVD, not used yet
        self.rf = 1  # receptive field size, default for dense layer
        self.conv2d_count = 1  # reset by slice iterator for back compatability with ww2x
        self.w_norm = 1 # reset if normalize, conv2D_norm, or glorot_fix used

        # to be used for conv2d_fft approach
        self.inputs_shape = []
        self.outputs_shape = []
        
        # permute ids
        self.permute_ids = []
        
        # evals 
        self.evals = None
        self.rand_evals = None
        
        # details, set by metaprogramming in apply_xxx() methods
        self.columns = []
        
        # conv2d_fft
        # only applies to Conv2D layers
        # layer, this would be some kind of layer weight options
        
        # original dimensions of the weight tensor for this layer
        self.weight_dims = None
        self.num_params = 0
        self.W_permuations = []
        
        # don't make if we set the weights externally
        if make_weights:
            self.make_weights()
            
        
    def add_column(self, name, value, prefix=""):
        """Add one output field, optionally scoped to an estimator."""
        name = prefix + name
        self.columns.append(name)
        self.__dict__[name] = value
        
    def add_expected_num_evals(self, pool, conv2d_fft):
        """Use layer dimensions for metadata-only calls, without an SVD."""
        count = self.M
        if pool:
            count = self.num_components if conv2d_fft else self.M * self.rf
        self.add_column("num_evals", count)

    def get_value(self, name):
        """Get value of a column"""
        return self.__dict__[name]
    
    def get_column(self, name):
        """Get value of a column"""
        return self.__dict__[name]
    
    # does not work ?
    def has_column(self, name):
        """Get value of a column"""
        return name in self.__dict__
        
    def get_row(self):
        """get a details dataframe row from the columns and metadata"""
        data = {}
        
        data['layer_id'] = self.layer_id
        data['name'] = self.name
        data['longname'] = self.longname
        data['layer_type'] = str(self.the_type)
        data['N'] = self.N
        data['M'] = self.M
        data['rf'] = self.rf
        if self.M > 0:
            data['Q'] = self.N/self.M
        else:
            data['Q'] = -1
        
        for col in self.columns:
            data[col] = self.__dict__[col]
                    
        return data
    
    
    def __repr__(self):
        return "WWLayer()"

    def __str__(self):
        return "WWLayer {}  {} {}  skipped {}".format(self.layer_id, self.name,
                                                        self.the_type, self.skipped)

    def copy(self):
        """Create a shallow copy of WWLayer, sharing the framework_layer with the original."""
        # Create a new instance with the same properties
        copied_layer = WWLayer(
            framework_layer=self.framework_layer,  # Share the same framework_layer
            layer_id=self.layer_id,
            skipped=self.skipped,
            make_weights=self.is_make_weights,
            params=self.params.copy()  # Assuming params is a dictionary and needs a shallow copy
        )
        return copied_layer
    
    def __deepcopy__(self, memo):
        """Custom deep copy implementation for WWLayer."""
        # Create a new instance with copied properties
        copied_layer = WWLayer(
            framework_layer=self.framework_layer, 
            layer_id=self.layer_id,
            skipped=self.skipped,
            make_weights=self.is_make_weights,
            params=self.params
        )
        return copied_layer

    
    def make_weights(self):
        """ Constructor for WWLayer class.  Make a ww (wrapper)_layer from a framework layer, or return None if layer is skipped.
        In particular , late uses specify filter on layer ids and names """
        
        has_weights = False;
        if not self.skipped:
            has_weights, weights, has_biases, biases = self.framework_layer.get_weights_and_biases()
            
            self.has_weights = has_weights
            self.has_biases = has_biases
            
            if has_biases:
                self.biases = biases   
                self.has_biases = True
            
            if has_weights:    
                self.weights = weights
                self.set_weight_matrices(weights)
    
        return self
        

    #
    # TODO: maybe break this up into get dimensions and then set weights
    #
    def set_weight_matrices(self, weights, combine_weights_and_biases=False):#, conv2d_fft=False, conv2d_norm=True):
        """extract the weight matrices from the framework layer weights (tensors)
        sets the weights and detailed properties on the ww (wrapper) layer 
        
        Sets parameters like N, M, rf, Wmats, num_components, ...
    
        conv2d_fft not supported yet
        
        
        TODO: support W+b """
   
        if not self.has_weights:
            logger.info("Layer {} {} has no weights".format(self.layer_id, self.name))
            return 
        
        the_type = self.the_type
        conv2d_fft = self.params[CONV2D_FFT]
        
        N, M, n_comp, rf = 0, 0, 0, 1.0
        Wmats = []
        
        # this may change if we treat Conv1D layyer differently 
        if (the_type == LAYER_TYPE.DENSE or the_type == LAYER_TYPE.CONV1D or the_type==LAYER_TYPE.EMBEDDING):
            Wmats = [self.weights]
            N, M = np.max(Wmats[0].shape), np.min(Wmats[0].shape)
            n_comp = M
            rf = 1
            
        # this is very slow with describe 
        elif the_type == LAYER_TYPE.CONV2D:
            if not conv2d_fft:
                Wmats, N, M, rf = self.conv2D_Wmats(weights, self.channels)
                n_comp = M*rf # TODO: bug fixed, check valid
            else:
                Wmats, N, M, n_comp = self.get_conv2d_fft(weights)
            
        elif the_type == LAYER_TYPE.NORM:
            #logger.info("Layer id {}  Layer norm has no matrices".format(self.layer_id))
            pass
        
        #TODO: add Bibirectional Layer here
        
        elif isinstance(self.framework_layer, PyStateDictLayer):
            pass
        
        else:
            logger.info("Layer Type Unknown: id {}  unknown type {} layer  {}".format(self.layer_id, the_type, type(self.framework_layer)))
    
        self.N = N
        self.M = M
        self.rf = rf
        self.Wmats = Wmats
        self.num_components = n_comp
        
        if len(self.weights)>0:
            self.weight_dims = self.weights.shape
            self.num_params = np.prod(self.weight_dims)
        else:
            self.weight_dims = 0
            self.num_params = 0
            
        return 
        
        
    def get_conv2d_fft(self, W, n=32):
        """Compute FFT of Conv2D CHANNELS, to apply SVD later"""
        
        logger.info("get_conv2d_fft on W {}".format(W.shape))

        # is pytorch or tensor style 
        s = W.shape
        logger.debug("    Conv2D SVD ({}): Analyzing ...".format(s))

        N, M, imax, jmax = s[0], s[1], s[2], s[3]
        # probably better just to check what col N is in 
        if N + M >= imax + jmax:
            logger.debug("[2,3] tensor shape detected: {}x{} (NxM), {}x{} (i,j)".format(N, M, imax, jmax))    
            fft_axes = [2, 3]
        else:
            N, M, imax, jmax = imax, jmax, N, M          
            fft_axes = [0, 1]
            logger.debug("[1,2] tensor shape detected: {}x{} (NxM), {}x{} (i,j)".format(N, M, imax, jmax))

        # Switch N, M if in wrong order
        if N < M:
            M, N = N, M

        #  receptive_field / kernel size
        rf = np.min([imax, jmax])
        # aspect ratio
        Q = N / M 
        # num non-zero eigenvalues  rf is receptive field size (sorry calculated again here)
        n_comp = rf * N * M
        
        logger.info("N={} M={} n_comp {} ".format(N, M, n_comp))

        # run FFT on each channel
        fft_grid = [n, n]
        fft_coefs = np.fft.fft2(W, fft_grid, axes=fft_axes)
        
        return [fft_coefs], N, M, n_comp

    
    def channel_str(self, channel):
        if channel==CHANNELS.FIRST:
            return "FIRST"
        elif channel==CHANNELS.LAST:
            return "LAST"
        else:
            return "UNKNOWN"
        
        
        
    def conv2D_Wmats(self, Wtensor, channels=CHANNELS.UNKNOWN):
        """Extract W slices from a 4 layer_id conv2D tensor of shape: (N,M,i,j) or (M,N,i,j).  
        Return ij (N x M) matrices, with receptive field size (rf) and channels flag (first or last)"""
        
        logger.debug("conv2D_Wmats")
        
        # TODO:  detect or use CHANNELS
        # if channels specified ...
    
        Wmats = []
        s = Wtensor.shape
        N, M, imax, jmax = s[0], s[1], s[2], s[3]
        
        if N + M >= imax + jmax:
            detected_channels= CHANNELS.LAST
        else:
            detected_channels= CHANNELS.FIRST
            

        if channels == CHANNELS.UNKNOWN :
            logger.debug("channels UNKNOWN, detected {}".format(self.channel_str(detected_channels)))
            channels= detected_channels

        if detected_channels == channels:
            if channels == CHANNELS.LAST:
                logger.debug("channels Last tensor shape: {}x{} (NxM), {}x{} (i,j)".format(N, M, imax, jmax))                
                for i in range(imax):
                    for j in range(jmax):
                        W = Wtensor[:, :, i, j]
                        if W.shape[0] < W.shape[1]:
                            N, M = M, N
                            W = W.T
                        Wmats.append(W)
                        
            else: #channels == CHANNELS.FIRST  # i, j, M, N
                M, N, imax, jmax = imax, jmax, N, M
                # check this       
                logger.debug("channels First shape: {}x{} (NxM), {}x{} (i,j)".format(N, M, imax, jmax))                
                for i in range(imax):
                    for j in range(jmax):
                        W = Wtensor[i, j, :, :]
                        if W.shape[1] < W.shape[0]:
                            N, M = M, N
                            W = W.T
                        Wmats.append(W)
                            
        elif detected_channels != channels:
            logger.warning("warning, expected channels {},  detected channels {}".format(self.channel_str(channels),self.channel_str(detected_channels)))
            # flip how we extract the Wmats
            # reverse of above extraction
            if detected_channels == CHANNELS.LAST:
                logger.debug("Flipping LAST to FIRST Channel, {}x{} ()x{}".format(N, M, imax, jmax))   
                for i in range(N):
                    for j in range(M):
                        W = Wtensor[i, j,:,:]
                        if imax < jmax:
                            W = W.T
                        Wmats.append(W)
                        
            else: #detected_channels == CHANNELS.FIRST:
                N, M, imax, jmax = imax, jmax, N, M   
                logger.debug("Flipping FIRST to LAST Channel, {}x{} ()x{}".format(N, M, imax, jmax))                
                # check this       
                for i in range(N):
                    for j in range(M):
                        W = Wtensor[:, :, i, j]
                        if imax < jmax:
                            W = W.T
                        Wmats.append(W)
            # final flip            
            N, M, imax, jmax = imax, jmax, N, M   
           
                
        rf = imax * jmax  # receptive field size             
        logger.debug("get_conv2D_Wmats N={} M={} rf= {} channels= {}".format(N, M, rf, channels))
    
        return Wmats, N, M, rf
    
    


    def permute_Wmats(self):
        """randomly permute the weights in a way they can unpermuted deterministically"""
        
        self.W_permuted_ids = []
        p_Wmats = []
        for W in self.Wmats:
            p_W, p_ids = permute_matrix(W)
            p_Wmats.append(p_W)
            self.W_permuted_ids.append(p_ids)
            
        return p_Wmats
            
    def unpermute_Wmats(self, Wmats):
        """unpermute the previously permuted, randomized weights"""
        
        unp_Wmats = []
        for W, p_ids in zip(Wmats, self.W_permuted_ids):       
            unp_W = unpermute_matrix(W, p_ids)
            unp_Wmats.append(unp_W)
            
        self.W_permuted_ids = []
            
        return unp_Wmats
    
    def flatten_weights(self):
        """Transform the original weights tensor into a vector"""
        return self.weights.reshape(self.num_params)
    
    def unflatten_weights(self, vec):
        """unflatten the vector back to the original tensor weights"""
        return vec.reshape(self.weight_dims)
    
    def reset_weights(self, W):
        """reset the layer framework weight tensor"""
        logger.fatal("not implemented yet")
        return
    
    
    def get_weights_and_biases(self):
        return self.framework_layer.get_weights_and_biases()
        
    def replace_layer_weights(self, W, B=None):
        return self.framework_layer.replace_layer_weights(W=W, B=B,)


    
    
class ModelIterator:
    """Iterator that loops over ww wrapper layers, with original matrices (tensors) and biases (optional) available.
    
    Note: only set the framework if the model has been already set
    
    """

    def __init__(self, model, framework = None, params=None, layer_map=None):
 
        if params is None: params = DEFAULT_PARAMS.copy()
        
        if model is None and framework is not None:
            logger.fatal("ModelIterator malformed")
            
        self.framework = framework
        if model is not None:
            self.model = model        
            self.framework = WeightWatcher.infer_framework(model)
            if WeightWatcher.valid_framework(self.framework):
                banner = WeightWatcher.load_framework_imports(self.framework)
                logger.info(banner)
                logger.info(f"framework from model = {self.framework}")
            else:
                logger.fatal("Could not infer framework from model, stopping")
                
         
        self.params = params
        if params[START_IDS]:
            start_id = params[START_IDS] 
        else:
            start_id = DEFAULT_START_ID
            if framework==FRAMEWORK.PYSTATEDICT:
                start_id = 1
                
        self.channels  = self.set_channels(params.get(CHANNELS_STR))
        
        self.layer_map = layer_map
        
        self.model_iter = self.model_iter_(model,start_id,layer_map)
        self.layer_iter = self.make_layer_iter_()            
  
    
    def __iter__(self):
        return self
    
    # Python 3 compatibility
    def __next__(self):
        return self.next()
    
    def next(self):
        curr_layer = next(self.layer_iter)
        if curr_layer:    
            return curr_layer
        else:
            raise StopIteration()
        
    
    
    def model_iter_(self, model, start_id=0, layer_map=None):
        """Return a generator for iterating over the layers in the model.  
        Also detects the framework being used. 
        Used by base class and child classes to iterate over the framework layers 
        
        start_id = 0 is included for back compability; really all counting should start at 1
        
        layer_map used by subclasses for SafeTensors , PyStateDIct
        
        """
        layer_iter = None
        
     
        # sart_id can be erro (for back compatability) or one (better)
        if self.framework == FRAMEWORK.KERAS:
            layer_iter = KerasLayer.get_layer_iterator(model, start_id=start_id) 
            
                        
        elif self.framework == FRAMEWORK.KERAS_H5_FILE:
            model = WeightWatcher.read_keras_h5_file(model)
            self.model = model
            self.framework = FRAMEWORK.KERAS
            layer_iter = KerasLayer.get_layer_iterator(model, start_id=start_id) 

        elif self.framework == FRAMEWORK.PYTORCH:
            layer_iter = PyTorchLayer.get_layer_iterator(model,start_id=start_id) 
 
        elif self.framework == FRAMEWORK.ONNX:
            layer_iter = ONNXLayer.get_layer_iterator(model) 
            
        elif self.framework == FRAMEWORK.PYSTATEDICT:
            layer_iter = PyStateDictLayer.get_layer_iterator(model, start_id=start_id) 
            
        elif self.framework == FRAMEWORK.WW_FLATFILES:
            config = WeightWatcher.read_pystatedict_config(model)
            layer_iter = WWFlatFile.get_layer_iterator(config, start_id=start_id) 
             
        elif self.framework == FRAMEWORK.PYSTATEDICT_DIR:
            layer_iter = PyStateDictDir.get_layer_iterator(
                model, start_id=start_id, layer_map=layer_map,
                include_moe_experts=self.params.get("include_moe_experts", False))

            
        else:
            layer_iter = None
            
        return layer_iter
                      
    def make_layer_iter_(self):
        """The layer iterator for this class / instance.
         Override this method to change the type of iterator used by the child class"""
        return self.model_iter
    
    
    #TODO: this should be deprecated
    def set_channels(self, channels=None):
        """Set the channels flag for the framework, with the ability to override"""
                
        the_channel = CHANNELS.UNKNOWN
        if channels is None:
            if self.framework == FRAMEWORK.KERAS:
                the_channel = CHANNELS.FIRST
                
            elif self.framework == FRAMEWORK.PYTORCH:
                the_channel = CHANNELS.LAST
                
            elif self.framework == FRAMEWORK.ONNX:
                the_channel = CHANNELS.LAST
        elif channels(channels, str):
            if channels.lower()=='first':
                the_channel=CHANNELS.FIRST
                
            elif channels.lower()=='last':
                the_channel=CHANNELS.LAST
                
        return the_channel


class WWLayerIterator(ModelIterator):
    """Creates an iterator that generates WWLayer wrapper objects to the model layers"""

    def __init__(self, model, framework, params=None, filters=[], layer_map=None):
        """ 
        This is the base LayerIterator, used for most calculations
        
        layer_map is only used by models where layers can be  accessed by name from a dict (i.e SafeTensors)
        
        
        """
        
        if params is None: params = DEFAULT_PARAMS.copy()
        super().__init__(model, framework=framework,  params=params, layer_map=layer_map)
                
        self.filters = filters
        
        self.filter_ids = []
        self.filter_types = []
        self.filter_names = []
        
        self.layer_map = layer_map
        
        #issue 312 in progress 
        #$if self.layer_map is not None and params[SAFETENSORS]==True:
        #    return
        
        if type(filters) is not list:
            filters = [filters]
            
        for f in filters:
            tf = type(f)

            if tf is str and f in LAYER_TYPES_SUPPORTED:
                logger.info("Filtering layer by type {}".format(str(f)))
                self.filter_types.append(f)
            elif isinstance(f, numbers.Integral):
                logger.info("Filtering layer by id {}".format(f))
                self.filter_ids.append(int(f)) 
            elif tf is str:
                logger.info("Filtering layer by name {}".format(f))
                self.filter_names.append(f) 
            else:
                logger.warning("unknown filter type {} detected and ignored".format(tf))
                
        return
        
                
    def apply_filters(self, ww_layer):
        """Apply filters.  Set skipped False  if filter is applied to this layer, keeping the layer (or no filters, meaning all layers kept)"""
        ww_layer.skipped = False

        if self.filter_types is not None and len(self.filter_types) > 0:
            if ww_layer.the_type in self.filter_types:
                logger.debug("keeping layer {} {} with type {} ".format(ww_layer.layer_id, ww_layer.name , str(ww_layer.the_type)))
                ww_layer.skipped = False
            else:
                logger.debug("skipping layer {} {} with type {} ".format(ww_layer.layer_id, ww_layer.name , str(ww_layer.the_type)))
                ww_layer.skipped = True

        if self.filter_ids is not None and len(self.filter_ids) > 0:            
            # keep positive layer ids
            if np.min(self.filter_ids) >= 0:
                if ww_layer.layer_id in self.filter_ids:
                    logger.debug("keeping layer {} {} by id".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = False
                else:
                    logger.debug("skipping layer {} {} by id".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = True
            # or remove negative layer ids
            elif np.min(self.filter_ids) < 0:
                if -(ww_layer.layer_id) in self.filter_ids:
                    logger.debug("skipping layer {} {} by id".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = True
                else:
                    logger.debug("keeping layer {} {} by id".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = False

        if self.filter_names is not None and len(self.filter_names) > 0:
            
            # can either remove 1 or names or keep 1 or names, not both
            bool_list = [x.startswith("-") for x in self.filter_names]
            

            if not any(bool_list):
                if ww_layer.name in self.filter_names:
                    logger.debug("keeping layer {} {} by name ".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = False
                else:
                    logger.debug("skipping layer {} {} by name ".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = True
                
            elif all(bool_list):
                if f"-{ww_layer.name}" in self.filter_names:
                    logger.debug("skipping layer {} {} by name ".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped =True
                else:
                    logger.debug("keeping layer {} {} by name ".format(ww_layer.layer_id, ww_layer.name))
                    ww_layer.skipped = False
                    
            else:
                logger.critical("Input error, can only specify a list of names to keep or a lsit to skip")
     
        return ww_layer.skipped
    
    
    
    def ww_layer_iter_(self, model_iter=None):
        """Wrap and filter native layers from the model or a group of its layers."""
        
        for curr_layer in (self.model_iter if model_iter is None else model_iter):
            
            is_skipped = True
            is_supported = False
            
            if curr_layer.lazy and not curr_layer.skipped:
                is_skipped = self.apply_filters(curr_layer)
                if not is_skipped:
                    is_supported = self.layer_supported(curr_layer)
                if not is_skipped and is_supported:
                    logger.debug(f"creating lazy layer {curr_layer.layer_id}")
                    metadata_only = (self.params.get("attention_metadata", False) or
                                     (isinstance(curr_layer, SafeTensorProjection) and
                                      self.params.get("describe_moe_metadata", False)))
                    ww_layer = WWLayer(curr_layer, layer_id=curr_layer.layer_id, params=self.params,
                                       make_weights=not metadata_only)
                    if metadata_only:
                        ww_layer.M, ww_layer.N = curr_layer.M, curr_layer.N
                        ww_layer.num_components = curr_layer.M
                        ww_layer.has_weights = True
                    ww_layer.skipped = False
                else:
                    logger.debug(f"skipping lazy layer {curr_layer.layer_id}")
            else:
                # Skip unwanted native matrices before a host copy when the
                # caller selected specific synthetic products or FFT layers.
                if (self.params.get(CONV2D_FFT) or self.params.get("attention_blocks")) and self.apply_filters(curr_layer):
                    continue
                ww_layer = WWLayer(curr_layer, layer_id=curr_layer.layer_id, params=self.params)
                is_skipped = self.apply_filters(ww_layer)
                is_supported = self.layer_supported(ww_layer)

            if is_supported and not is_skipped:
                yield ww_layer    
                
                
                
    def make_layer_iter_(self):
        return self.ww_layer_iter_()
    
    
  
    def make_layer_map(self):
        """ Make a copy of the iterator, iterate over all layers, and make the layer_map
           
            We use cls=type(self) to allow recreating the iterator from a subclass
        """

        if self.layer_map is None:
            cls = type(self)
            iter_copy = cls(self.model, self.framework, params=self.params, filters=self.filters, layer_map=None)
            self.layer_map = [ww_layer.name for ww_layer in iter_copy.make_layer_iter_()]
    
        return self.layer_map
    
    
    
    def layer_supported(self, ww_layer):
        """Return true if this kind of layer is supported
        
        Supports the WWLayer, or a Lazy FranmeWork layer
        
        Layer object must have the following fileds:
            layer_id, name, longname, the_type, N, M, rf
        """
        
        supported = False

        layer_id = ww_layer.layer_id
        name = ww_layer.name
        longname = ww_layer.longname
        the_type = ww_layer.the_type
        
        N = ww_layer.N
        M = ww_layer.M
        rf = ww_layer.rf
        
        min_evals = self.params.get(MIN_EVALS)
        max_evals = self.params.get(MAX_EVALS)
        max_N = self.params.get(MAX_N)

        pool = self.params.get(POOL)
        # experimental
        if self.params.get(FFT):
            rf = 1.0
            
        # deprecated
        # ww2x = self.params.get(WW2X)
        conv2d_fft = self.params.get(CONV2D_FFT)
        
        logger.debug("layer_supported  N {} max evals {}".format(N, max_evals))
        
        if ww_layer.skipped:
            logger.debug("Layer {} {} is skipped".format(layer_id, name))
            return False
            
        elif not ww_layer.has_weights:
            logger.debug("layer not supported: Layer {} {} has no weights".format(layer_id, name))
            return False
        
        elif the_type is LAYER_TYPE.UNKNOWN:
            logger.debug("layer not supported: Layer {} {} type {} unknown".format(layer_id, name, the_type))
            return False
        
        elif the_type in [LAYER_TYPE.FLATTENED, LAYER_TYPE.NORM]:
            logger.debug("layer not supported: Layer {} {} type {} not supported".format(layer_id, name, the_type))
            return False
        
        
        elif not pool and min_evals and M  <  min_evals:
            logger.debug("layer not supported: Layer {} {}: num_evals {} <  min_evals {}".format(layer_id, name, M, min_evals))
            return False
                  
        elif not pool and max_evals and M  >  max_evals:
            logger.debug("layer not supported: Layer {} {}: num_evals {} > max_evals {}".format(layer_id, name, N, max_evals))
            return False

        elif (pool) and (not conv2d_fft) and min_evals and M * rf < min_evals:
            logger.debug("layer not supported: Layer {} {}: num_evals {} <  min_evals {}".format(layer_id, name, M * rf, min_evals))
            return False
                  
        elif (pool)  and (not conv2d_fft) and max_evals and M * rf > max_evals:
            logger.debug("layer not supported: Layer {} {}: num_evals {} > max_evals {}".format(layer_id, name,  M * rf, max_evals))
            return False
        
        elif N > max_N:
            logger.debug("layer not supported: Layer {} {}: N*rf {} > max_evals {}".format(layer_id, name, N , max_N))
            return False
        
        elif the_type in [LAYER_TYPE.DENSE, LAYER_TYPE.CONV1D, LAYER_TYPE.CONV2D, LAYER_TYPE.EMBEDDING]:
            supported = True
            
               
        return supported
    

class WW2xSliceIterator(WWLayerIterator):
    """Iterator variant that breaks Conv2D layers into slices for back compatability; used when NOT POOLING"""
    from copy import deepcopy

    def ww_slice_iter_(self):
        
        for ww_layer in self.ww_layer_iter_():
            if ww_layer.the_type == LAYER_TYPE.CONV2D:
                layer_id = ww_layer.layer_id                
                count = len(ww_layer.Wmats)
                for iw, W in enumerate(ww_layer.Wmats):
                    ww_slice = deepcopy(ww_layer)
                    ww_slice.Wmats = [W]
                    ww_slice.conv2d_count = count

                    slice_id = iw
                    ww_slice.add_column("slice_id", slice_id)
                    ww_slice.plot_id = f"{layer_id}:{slice_id}"

                    yield ww_slice

            else:
                ww_layer.add_column("slice_id", 0)
                yield ww_layer
                
    def make_layer_iter_(self):
        return self.ww_slice_iter_()
    


class WWIntraLayerIterator(WW2xSliceIterator):
    """Iterator variant that iterates over N-1 layer pairs, forms ESD for cross correlations
        
    Note:  apply_esd computes eigenvalues
           for intra-layer fits, we need the singular values of X, not the eigenvalues
           so, for coinsistancy with other methods, we need to mix the notation
    
    """
    from copy import deepcopy
    
    prev_layer = None

    def ww_intralayer_iter_(self): 
               
        # TODO: detect the layer ordering and flip accordingly
        # for  all layers the same way
        def align_mats(W0, W1):
            """align the mats so that one can take X = np.dot(W0,W1)
            
            i.e:  W0.shape[1]==W1.shape[0] along the shared dimension  
            """
            
            logger.info("aligning {} {}".format(W0.shape, W1.shape))      
            N0, M0 = np.max(W0.shape),  np.min(W0.shape)
            N1, M1 = np.max(W1.shape),  np.min(W1.shape)
            
            shapes = [W0.shape[0], W0.shape[1], W1.shape[0], W1.shape[1]]
            N, M = np.max(shapes), np.min(shapes)
            
            # do these arrays share a dimension ?
            shared_dim = None
            for x in np.unique(shapes):
                shapes.remove(x)
            if len(shapes) > 0:
                shared_dim = np.max(shapes)
                    
                logger.debug("found shared dim = {}".format(shared_dim))
                    
                if not shared_dim:
                    logger.warning("Cannot align W0={} with W1={}".format(W0.shape, W1.shape))
                    return W0, W1
                    
                if W0.shape[1] != shared_dim:
                    W0 = np.transpose(W0)
                        
                if W1.shape[0] != shared_dim:
                    W1 = np.transpose(W1)
                            
            return W0, W1
                        
   
        ## Need to look at all W, currently just doing 1
        for ww_layer in self.ww_layer_iter_():
            if self.prev_layer is None:
                self.prev_layer = deepcopy(ww_layer)
            else:
                name = "{} X {} ".format(self.prev_layer.layer_id, ww_layer.layer_id)
                logger.info("Analyzing {}  ".format(name))

                W0 = self.prev_layer.Wmats[0]                                                                  
                W1 = ww_layer.Wmats[0]
                W0, W1 = align_mats(W0, W1)
                
                self.prev_layer = deepcopy(ww_layer)
                ww_intralayer = deepcopy(ww_layer)
                ww_intralayer.name = name
                
                # NEED TO LOOK AT ALL LAYERS
                ww_intralayer.count = 1
                
                sparsify=self.params[SPARSIFY]
                
                if W0.shape[1]!=W1.shape[0]:
                    logger.info(" {} not compatible, skipping".format(name))
                else:            
                    norm12 = np.linalg.norm(W0)*np.linalg.norm(W1)  # probably wrong 
                    if sparsify:
                        logger.info("sparsifying overlaps")
                        M = np.min(W1.shape[0])
                        S = np.random.randint(2, size=M*M)
                        S = S.reshape((M,M))
                        norm12 = norm12+np.sqrt(np.linalg.norm(S)) # probably wrong 
                        X = np.dot(np.dot(W0,S),W1)/(norm12)
                    else:
                        logger.info("direct overlaps")
                        X = np.dot(W0,W1)/(norm12)
                    ww_intralayer.Wmats = [X]
                    ww_intralayer.N = np.max(X.shape)
                    ww_intralayer.M = np.min(X.shape)
                    
                    ww_intralayer.add_column("Xflag", True)
                  
                    yield ww_intralayer

                
    def make_layer_iter_(self):
        return self.ww_intralayer_iter_()
    
    
class WWStackedLayerIterator(WWLayerIterator):
    """Iterator variant that stcaks all weight matrices into a single WWLayer
    
    Notes: 
    - Only supports pool=True (ww2x=False )
    
    - The layer can be analyzed, but does not yet support SVDSmoothing, etc 
    
    - Each layer matrix is normalized by the Frobenius norm  W=W/||W||_F

    - Each layer matrix is padded with zeros to the right,  i.e
    
        [1, 2, 0, 0, 0, 0]
        [3, 4, 0, 0, 0, 0]
        [5, 6, 7, 8, 0, 0]
        [9, 9, 9, 9, 0, 0]
        ...
    
    """

    def ww_stacked_iter_(self):
        
        # find the maximum dimensions so we can pad the matrices
        ww_stacked_layer = None
        Wmats = []
        for ww_layer in self.ww_layer_iter_():
            
            # Here, I just lazily copy an older layer
            # really, we should creat the WWLayer using the init() constructor
            if ww_stacked_layer is None:
                ww_stacked_layer =  deepcopy(ww_layer)
                ww_stacked_layer.the_type =  LAYER_TYPE.STACKED
                ww_stacked_layer.layer_id = 0  
                ww_stacked_layer.name = "Stacked Layer"
                
            # first attempt
            #Wmats.extend(ww_layer.Wmats)
            
            # second attempt
            #  stack all the conv2d matrices horizontally first
            if len(ww_layer.Wmats)>1:
                W = np.hstack(ww_layer.Wmats)
            else:
                W = ww_layer.Wmats[0]   
                
            #N, M =  W.shape[0],  W.shape[1]
            #if N < M:
            #    W = W.T            
            Wmats.append(W)
             
        #  Layer Matrices  are padded with zeros 
        #   i.e: [1,2,3,4, 0,0,0,0] so to the same width
        # 
        
        Ms = [int(W.shape[1]) for W in Wmats]
        
        Mmax, Mmin = np.max(Ms), np.min(Ms)
                        
        Wmats_padded = []
        for W in Wmats:             
            Height, Width = W.shape[0], W.shape[1]
#            fixed above
#            if Height > Width:
#                W = W.T
            #Height, Width = W.shape[0], W.shape[1]
               
            #W = W/np.linalg.norm(W)
            W = (W - np.median(W))/stats.median_abs_deviation(W)
            W = np.pad(W, ((0, 0), (0, Mmax-Width)) ) 
            Wmats_padded.append(W)
                
        W_stacked = np.vstack(Wmats_padded)
        N, M = W_stacked.shape[0],  W_stacked.shape[1]
        if N < M:
            W_stacked = W_stacked.T
            N, M = W_stacked.shape[0],  W_stacked.shape[1]
                    
        ww_stacked_layer.Wmats = [W_stacked]

        ww_stacked_layer.N = N
        ww_stacked_layer.M = M
        ww_stacked_layer.rf = 1
        
        
        # This needs to be reset and used properly , eventually
        # the effective M, used for Q, will be much smaller 
        # if there are a huge number of zero eigenvalues 
        self.num_components = M  # default for full SVD, not used yet
        
        yield ww_stacked_layer
                
    def make_layer_iter_(self):
        return self.ww_stacked_iter_()
    


    
class WWPeftLayerIterator(WWLayerIterator):
    """ Iterates over a layer and creates an extended model
      
        For every layer, we check it there is a LORA update
        If present,  
           the A layer is replaced with full lora update,  np.dot(A.T, B.T)
           the B layer is W + Lora update
           
        This will NOT be called  if params.PEFT=False
        
        Assumes base_layer, lora_a, lora_b are in this order
    
        # TODO:  check names ?
        
        PEFT_WITH_BASE => compute the base layer if it can be found
             (not really supported, legacy code)
    """
    
    def __init__(self, model, framework, params=None, filters=[]):
        self.peft_only = params[PEFT]!=PEFT_WITH_BASE
        super().__init__(model, framework=framework, filters=filters, params=params)   
    
    
    def update_peft_layers(self, A_layer, B_layer, last_W):
        transpose = False
        A = A_layer.Wmats[0]
        B = B_layer.Wmats[0]


        # switch order or not ?
        if A.shape[0] > A.shape[1]:
            logger.debug("Transposing A ")
            transpose = True
            A = A.T

        if B.shape[1]!=A.shape[0]:
            logger.debug("Transposing B ")
            B = B.T

        if B.shape[1]!=A.shape[0]: 
            logger.warning(f"LoRA matrices can not be aligned AB shape as {B.shape} x {A.shape} ")

        lora_rank = min(A.shape)

        BA = np.dot(B,A)  

        A_layer.Wmats[0] = BA
        A_layer.N = max(BA.shape)
        A_layer.M = min(BA.shape)
        A_layer.name = A_layer.name.replace("lora_A", "lora_BA")   
        A_layer.longname = A_layer.longname.replace("lora_A", "lora_BA")    
        A_layer.num_components = lora_rank
        A_layer.peft = True

        # if we are onlyb analyzing the adpater_model.bin. this is skipped
        # not entirely sure about the updates with transpose
        if last_W is None:  
            transpose = False

        else:
            if transpose:  
                updated_W = last_W + BA.T
            else:
                updated_W = last_W + BA


            B_layer.Wmats[0] = updated_W
            B_layer.N = max(updated_W.shape)
            B_layer.M = min(updated_W.shape)
            B_layer.name = B_layer.name.replace("lora_B", "lora_W_plus_AB")
            B_layer.longname = B_layer.longname.replace("lora_B", "lora_W_plus_AB")
            B_layer.num_components = lora_rank

            if self.peft_only:
                B_layer.skipped = True
            else:
                B_layer.peft = True
                
        return B_layer
                
                                
                
    
    def ww_peft_iter(self):
    
        last_W = None
        AB_layers = []
               
        for ww_layer in self.ww_layer_iter_():
            ww_layer.add_column("peft", False)
            if ww_layer.the_type == LAYER_TYPE.DENSE and 'lora_' in ww_layer.longname:
            
                if 'lora_A' in ww_layer.longname:
                    
                    A_layer = ww_layer  
                    A = A_layer.Wmats[0]
                    AB_layers.append(A_layer)
                        
                elif 'lora_B' in ww_layer.longname:
                    B_layer = ww_layer
                    
                    if self.peft_only:
                        last_W = None
                        
                    self.update_peft_layers(A_layer, B_layer, last_W)
                    
                    if last_W is not None:  
                        if self.peft_only:
                            B_layer.skipped = True
                        else:
                            B_layer.peft = True
                        AB_layers.append(B_layer)

                    while len(AB_layers)>0:
                        yield AB_layers.pop()
            
                else:
                    logger.warning(f"unknown lora layer {ww_layer.longname}")
            
            else:
                last_W = ww_layer.Wmats[0]
            
                if self.peft_only:
                    ww_layer.skipped = True
                yield ww_layer
    
                
                
    def make_layer_iter_(self):
        return self.ww_peft_iter()
    
    


class WWDeltaLayerIterator(WWLayerIterator):
    """ Combines 2 layer iterators, and iterates over 2 layers
    
        W_delta := W_model - W_base  (biases currently ignored)
        
        TODO:  ensure layers are aligned (when using 1 safetensors, 1 other)
        ALSO:  need layer_id map for correlation flow
        
        ALSO:  can we 'force' the framework ?
        
        NOTE: filters don't work here with safetensors:  see  git issue #312
    
    """
    
    def __init__(self, base_model, base_framework,  model, framework, filters=[], params=None, Iterator_Class=WWLayerIterator):
    
        if params is None: params = DEFAULT_PARAMS.copy()
        
        self.iter_left = Iterator_Class(model, framework=framework,   filters=filters, params=params)   
        
        # warning: this creates a copy of the iterator and iterates over the all layers
        layer_map = self.iter_left.make_layer_map()
        if layer_map is not None and len(layer_map)>0:
            logger.info(f"Using model layer map, num layers={len(layer_map)}")
            
        # warning: layer_map may be ignored
        self.iter_right = Iterator_Class(base_model, framework=base_framework,  filters=filters, params=params, layer_map=layer_map)   
        
        super().__init__(model, framework=framework, filters=filters, params=params, layer_map=layer_map)   

    #
    # # TODO: deal with case when base does not contain a layer
    # # layers may be added wnen FTing
    # def ww_layer_iter_(self):   
    #     from copy import deepcopy
    #
    #     for left_layer, right_layer in zip(self.iter_left, self.iter_right):
    #
    #             logger.info(f"{left_layer.name} <-> {right_layer.name}")
    #             base_name = left_layer.name
    #             model_name = right_layer.name
    #
    #             # TODO: check longnames first
    #             # 
    #
    #             # sometimes we need to skip the first (and last) layer 
    #             if base_name not in model_name:
    #                 logger.warning(f"Skipping base model layer {base_name}")
    #
    #                 left_layer = self.iter_left.next()
    #                 base_name = left_layer.name
    #                 logger.info(f"{left_layer.name} <-> {right_layer.name}")       
    #
    #             ww_layer = deepcopy(left_layer)
    #
    #             if ww_layer.has_weights:
    #                 left_Wmats = left_layer.Wmats
    #                 right_Wmats = right_layer.Wmats
    #                 if len(right_Wmats) > 0:   
    #                     Wmats = []
    #                     for W_left,  W_right in zip(left_Wmats, right_Wmats):
    #                         if W_left is not None:
    #                             if W_left.shape == W_right.shape:
    #                                 Wmats.append(W_left -  W_right )
    #                             elif W_left.shape == W_right.T.shape:
    #                                  Wmats.append(W_left -  W_right.T )
    #                             else: 
    #                                 logger.warning(f"W_left.shape, W_right.shape not compatable {W_left.shape } != {W_right.shape }")
    #                                 W_zero = np.zeros_like(W_left)
    #                                 Wmats.append(W_zero)
    #                         else:
    #                             Wmats.append(None)
    #                     ww_layer.Wmats = Wmats 
    #                 else:
    #                     logger.warning(f"skiping base model layer left_layer. name, not removing")
    #
    #             #  its possible the fine tuned model did not update the biases...may need to treat this case too
    #             if ww_layer.has_biases:
    #                 left_biases = left_layer.biases
    #                 right_biases = right_layer.biases
    #                 biases = []
    #                 for B_left,  B_right in zip(left_biases, right_biases):
    #                     if B_left is not None:
    #                         biases.append(B_left -  B_right )
    #                     else:
    #                         biases.append(None)
    #                 ww_layer.biases = biases 
    #
    #             yield ww_layer    
    #
    #
    #
    #     return self.ww_layer_iter_()
    
    def ww_layer_iter_(self):
        """
        Iterate over layers from two models (`iter_left` and `iter_right`), processing them in pairs when possible. 
        If a layer from `iter_left` does not have a corresponding layer in `iter_right`, it is processed independently.
        
        Yields:
            ww_layer: A processed layer from the `iter_left` model with any differences computed against the corresponding
                      `iter_right` model layer if available.
        """
    
        from copy import deepcopy
    
        # Create an iterator for the right layers
        right_iter = iter(self.iter_right)
        right_layer = next(right_iter, None)
            
        for left_layer in self.iter_left:
            base_name = left_layer.name
            logger.info(f"processing {base_name}")

            # Check if there is a corresponding right layer
            if right_layer is not None and base_name in right_layer.name:
                # Matching layer found
                logger.info(f"{left_layer.name} <-> {right_layer.name}")
                model_name = right_layer.name
    
                ww_layer = deepcopy(left_layer)
    
                if ww_layer.has_weights:
                    left_Wmats = left_layer.Wmats
                    right_Wmats = right_layer.Wmats
                    Wmats = []
                    for W_left, W_right in zip(left_Wmats, right_Wmats):
                        if W_left is not None:
                            if W_left.shape == W_right.shape:
                                Wmats.append(W_left - W_right)
                            elif W_left.shape == W_right.T.shape:
                                Wmats.append(W_left - W_right.T)
                            else:
                                logger.warning(f"W_left.shape, W_right.shape not compatible {W_left.shape} != {W_right.shape}")
                                W_zero = np.zeros_like(W_left)
                                Wmats.append(W_zero)
                        else:
                            Wmats.append(None)
                    ww_layer.Wmats = Wmats
    
                # Handle biases
                if ww_layer.has_biases:
                    left_biases = left_layer.biases
                    right_biases = right_layer.biases
                    biases = []
                    for B_left, B_right in zip(left_biases, right_biases):
                        if B_left is not None:
                            biases.append(B_left - B_right)
                        else:
                            biases.append(None)
                    ww_layer.biases = biases
    
                # Move to the next right layer
                right_layer = next(right_iter, None)
    
            else:
                # No matching right layer, process the left layer independently
                logger.info(f"Processing left layer {left_layer.name} independently")
                ww_layer = deepcopy(left_layer)
    
                if ww_layer.has_weights:
                    ww_layer.Wmats = left_layer.Wmats
    
                if ww_layer.has_biases:
                    ww_layer.biases = left_layer.biases
    
            # Yield the processed layer
            yield ww_layer
    
        return self.ww_layer_iter_()


    
class WeightWatcher:

    # add base model
    def __init__(self, model=None, framework=None, base_model=None, log_level=None):
        """ model is set or is none
            the framework can be set or it is inferred
        
            valid frameworks = 'keras' | 'pytorch' | 'onnx' | ww.KERAS | ww.PYTORCH | ww.ONNX
        
            log_level can be set may not currently work """
        
        logger.info(f" __init__: {model}, {base_model}")

        
        if log_level:
            logger.setLevel(log_level)
        
        self.model = model
        self.base_model = base_model
        
        self.details = None
        self.framework = None
        
        self.results = None

        banner = self.banner()

        if model is not None:
            framework = self.infer_framework(model)
            if WeightWatcher.valid_framework(framework):
                self.framework = framework
                banner += "\n"+ self.load_framework_imports(framework)
            else:
                logger.fatal("Could not infer framework from model, stopping")
                
        if model is None and base_model is not None:
            logger.fatal("Model can not be none if base_model is not None")
            
        if base_model is not None:
            base_framework = self.infer_framework(base_model)
            if not WeightWatcher.valid_framework(base_framework):
                logger.fatal("Could not infer framework from base_model, stopping")
            elif base_framework != self.framework:
                banner += "\n"+ self.load_framework_imports(base_framework)
        
            if base_framework!=self.framework:
                 logger.fatal(f"base_framework {base_framework} is different from model framework {self.framework}, stopping")
                 
        logger.info(banner)
        
        
  
    
    # TODO: fix or deprecate
    def header(self):
        """WeightWatcher v0.1.dev0 by Calculation Consulting"""
#        from weightwatcher import __name__, __version__, __author__, __description__, __url__
#        return "{} v{} by {}\n{}\n{}".format(__name__, __version__, __author__, __description__, __url__)
        return ""

    # TODO: improve banner
    def banner(self):
        versions = "\npython      version {}".format(sys.version)
        versions += "\nnumpy       version {}".format(np.__version__)            
        #versions += "\ntensforflow version {}".format(tf_version)
        #versions += "\nkeras       version {}".format(keras_version)
        return "\n{}{}".format(self.header(), versions)

    def __repr__(self):
        done = bool(self.results)
        txt = "\nAnalysis done: {}".format(done)
        return "{}{}".format(self.header(), txt)
   
        
    @staticmethod
    def valid_framework(framework):
        """is a valid FRAMEWORK constant """
        valid = framework in [ FRAMEWORK.KERAS, FRAMEWORK.PYTORCH, FRAMEWORK.PYSTATEDICT, FRAMEWORK.PYSTATEDICT_DIR, FRAMEWORK.ONNX,  FRAMEWORK.WW_FLATFILES]
        return valid

    @staticmethod
    def _append_longname(label, longname):
        if _is_empty_string(longname):
            return label
        suffix = f"({longname})"
        if suffix in label:
            return label
        return f"{label} {suffix}"

    @staticmethod
    def _preferred_layer_name(ww_layer):
        if not _is_empty_string(getattr(ww_layer, 'longname', None)):
            return ww_layer.longname
        if not _is_empty_string(getattr(ww_layer, 'name', None)):
            return ww_layer.name
        return ""
        
    
    @staticmethod
    def infer_framework(model):
        """Tries to infer the model framework.
        If a directory, looks inside to find model formats,  and in this order:  
                 ECTORY  (SAFETENSORS, PYTORCH), WWFlatFile (i.e. numpy flat file))
        
        
        """
          
        def is_framework(name='UNKNOWN'):
            found = False
            for cls in inspect.getmro(type(model)):
                found |= name in str(cls)
                                                          
            return found 
    
        framework = FRAMEWORK.UNKNOWN
        if model is not None:
            
            if is_framework(name='torch'):
                return FRAMEWORK.PYTORCH
            elif is_framework(name='keras'):
                return FRAMEWORK.KERAS 
            elif is_framework(name='onnx'):
                return FRAMEWORK.ONNX
            elif is_framework(name='OrderedDict') or is_framework(name='dict'):
                # currently only pystatedict is supported
                # but this could be changed
                # we could dig inside the model and find the weight types, 
                return FRAMEWORK.PYSTATEDICT
            
            elif (isinstance(model, (str, os.PathLike)) and os.path.isfile(model)
                  and os.fspath(model).endswith(".safetensors")):
                return FRAMEWORK.PYSTATEDICT_DIR
            elif isinstance(model, (str, os.PathLike)) and os.path.isdir(model):
                format, fileglob = WeightWatcher.infer_model_file_format(model)
                if format in [MODEL_FILE_FORMATS.PYTORCH, MODEL_FILE_FORMATS.SAFETENSORS]:
                    return FRAMEWORK.PYSTATEDICT_DIR
                elif format == MODEL_FILE_FORMATS.WW_FLATFILES:
                    return FRAMEWORK.WW_FLATFILES
                elif format == FRAMEWORK.KERAS_H5_FILE:
                    return FRAMEWORK.KERAS_H5_FILE
                else:
                    logger.fatal(f"Directory {model} does not contain any known files")
            #
            # elif model is a json fole
            #    return FRAMEWORK.KERASJSONFILE
                
        return framework


    @staticmethod
    def infer_model_file_format(model_dir):
        """inspect the files in the model_dir, determine the fileformat
        
            looks first for SAFETENSORS
            if not found, looks for PYTORCH
            
            format = MODEL_FILE_FORMATS.SAFETENSORS | MODEL_FILE_FORMATS.PYTORCH | WW_FILE | UNKNOWN
            
            returns: format, fileglob
        """
             
        format = UNKNOWN
        fileglob = UNKNOWN
                
        # first, try SAFETENSORS
        fileglob = f"{model_dir}/model*safetensors"
        num_files = len(glob.glob(fileglob))
        if num_files > 0:
            format = MODEL_FILE_FORMATS.SAFETENSORS
            return format, fileglob
        
        # first, try SAFETENSORS
        fileglob = f"{model_dir}/adapter_model*safetensors"
        num_files = len(glob.glob(fileglob))
        if num_files > 0:
            format = MODEL_FILE_FORMATS.SAFETENSORS
            return format, fileglob
       
       
        fileglob = f"{model_dir}/pytorch_model*bin"
        num_files = len(glob.glob(fileglob))
        if num_files > 0:
            format = MODEL_FILE_FORMATS.PYTORCH
            return format, fileglob
        
        
        fileglob = f"{model_dir}/adapter_model*bin"
        num_files = len(glob.glob(fileglob))
        if num_files > 0:
            format = MODEL_FILE_FORMATS.PYTORCH
            return format, fileglob

        
        fileglob = f"{model_dir}/*weight*npy"
        num_files = len(glob.glob(fileglob))
        if num_files > 0:
            format = MODEL_FILE_FORMATS.WW_FLATFILES
            return format, fileglob
        
        
        fileglob = f"{model_dir}/*h5"
        num_files = len(glob.glob(fileglob))
        if num_files > 0:
            format = MODEL_FILE_FORMATS.KERAS_H5_FILE
            return format, fileglob

                 
        # Some local exports split attention blocks into individually named shards.
        fileglob = f"{model_dir}/*.safetensors"
        if glob.glob(fileglob):
            return MODEL_FILE_FORMATS.SAFETENSORS, fileglob

        format = UNKNOWN
        fileglob = UNKNOWN
            
        return format, fileglob

   
    @staticmethod
    def load_framework_imports(framework):
        """load tensorflow, pytorch, or onnx depending on the framework 
        
        returns a banner to display """

        banner = ""
        if framework==FRAMEWORK.KERAS:
            #import tensorflow as tf
            #from tensorflow import keras
            
            global tf, keras
            try:
                tf = importlib.import_module('tensorflow')
                keras = importlib.import_module('tensorflow.keras')
        
                banner = f"tensorflow version {tf.__version__}"+"\n"
                #banner += f"keras version {keras.__version__}"
            except ImportError:
                logger.fatal("Can not load tensorflow or keras, stopping")
            
        elif framework in [FRAMEWORK.PYTORCH, FRAMEWORK.PYSTATEDICT, FRAMEWORK.PYSTATEDICT_DIR, FRAMEWORK.WW_FLATFILES] :
            
            global torch, nn
            try:
                torch = importlib.import_module('torch')
    
                banner = f"torch version {torch.__version__}"
            except ImportError:
                logger.fatal("Can not load torch,  stopping")
            

        #TODO: this doesn't work; IDK why yet, hacked in the ONNX layer
        elif framework==FRAMEWORK.ONNX:
            try:
                import onnx
                from onnx import numpy_helper
                banner = f"onnx version {onnx.__version__}"   
            except ImportError:
                logger.fatal("Can not load ONNX, stopping")
                
        else:
            logger.warning(f"Unknown or unsupported framework {framework}")
            banner = ""
                
        return banner
    
    
    # # TODO: moved from iterator    
    # # redo such that we don't have to include modules until framework detected
    # @deprecated
    # def set_framework(self, model, framework=None):
    #     """Sets the framework (if specified) or infers it
    #
    #      """
    #
    #     framework = FRAMEWORK.UNKNOWN
    #     if hasattr(self.model, LAYERS):
    #         framework = FRAMEWORK.KERAS
    #
    #     elif hasattr(self.model, 'modules'):
    #         framework = FRAMEWORK.PYTORCH
    #
    #     elif isinstance(self.model, onnx.onnx_ml_pb2.ModelProto):  #@pydevd suppress warning
    #
    #         framework = FRAMEWORK.ONNX
    #
    #     elif isinstance(self.model, str):
    #         if os.path.exists(self.model) and os.path.isdir(self.model):  
    #             logger.info("Expecting model is a directory containing pyTorch state_dict files")
    #             framework = FRAMEWORK.PYSTATEDICT
    #         else:
    #             logger.error(f"unknown model folder {self.model}")
    #
    #     return framework
    
    
    def same_models(self, model_1, model_2):
        """Compare models to see if they are the same architecture.
        Not really impelemnted yet"""
    
        same = True
        
        framework_1 = self.infer_framework(model_1)
        framework_2 = self.infer_framework(model_2)

        same = (framework_1 == framework_2)
        if not same:
            return False
        
        layer_iter_1 = WWLayerIterator(model_1)
        layer_iter_2 = WWLayerIterator(model_2)
        #TODO: finish     

        return same


    # TODO: unit test (and move to RMT util?)
    def matrix_distance(self, W1, W2, method=EUCLIDEAN):
        """helper method to compute the matrix distance or overlap
        
         currently supports EUCLIDEAN, CKA (uncentered) 
         
         Note: this works for 1-d matrices (vectors) also
         
        """
        
        dist = 0.0
        # valid method ?
        valid_params = method in [RAW, EUCLIDEAN, CKA]

        valid_input = True
        if W1 is None or W2 is None:
            logger.warning("Weight matries are Null")
            valid_input = False
        elif W1.shape!=W2.shape:
            logger.warning(f"Weight matrices are different shapes:  {W1.shape} =/= {W2.shape}")
            valid_input = False

        if not valid_params or not valid_input:
            logger.fatal("invalid input, stopping")
            return ERROR


        if method in [RAW, EUCLIDEAN]:
            dist = np.linalg.norm(W1-W2)
        elif method==CKA:
            # TODO:  replace with a call to the Apache 2.0 python codde for CKA
            # These methods will be add to RMT_Util or just from CKA.oy directly
            
            dist = np.linalg.norm(np.dot(W1.T,W2))
            norm1 =  np.linalg.norm(np.dot(W1.T,W1))
            norm2 =  np.linalg.norm(np.dot(W2,W2.T))
            norm = np.sqrt(norm1*norm2)
            if norm < 0.000001:
                norm = norm + 0.000001
            dist = dist / norm
        else:
            logger.warning(f"Unknown distances method {CKA}")

        return dist


    def model_deltas(self, model_1, model_2, layers = [], start_ids = 0):
        """Compute the deltas  (or difference) between the weight matrices of two models"""
        
    
    # TODO:
    # replace with iterator that forms T2-T2
    # then, raw is just T-T 4D tensor
    # and not raw is just pool=False
    #
   
    
    def distances(self, model_1, model_2,  method = RAW,
                  layers = [], start_ids = 0, pool = True, channels = None):
        """Compute the distances between model_1 and model_2 for each layer. 
        Reports Frobenius norm of the distance between each layer weights (tensor)
        

        methods: 
             'raw'      ||W_1-W_2|| , but using raw tensores (not supported yet)

             'euclidean'      ||W_1-W_2|| , using layer weight matrices that are extracted

             'cka'     || W_1 . W_2|| / ||W1|| ||W12||   (not centered yet)
           
        output: avg delta W, a details dataframe
           
        models should be the same size and from the same framework
           
           
        Note: conv2d_ftt is not supported
        """
        
        params = DEFAULT_PARAMS.copy()
        # not implemented here : 
        #params[CONV2D_FFT] = conv2d_fft
        
        params[POOL] = pool  
        params[CHANNELS_STR] = channels
        params[LAYERS] = layers
        # not implemented here:
        # params[STACKED] = stacked
        params[START_IDS] = start_ids

        logger.info("params {}".format(params))
        if not WeightWatcher.valid_params(params):
            msg = "Error, params not valid: \n {}".format(params)
            logger.error(msg)
            raise Exception(msg)
        params = self.normalize_params(params)
        
        #if method==CKA and ww2x is not True:
        #    msg = "can not process Conv2D layers with CKA unless ww2x=True | pool=False"
        #    logger.error(msg)
        #    raise Exception(msg)

        #  specific distance input checks here
        if method is None:
            method == RAW
        else:
            method = method.lower()
        if method not in [RAW, EUCLIDEAN, CKA]:
            msg = "Error, method not valid: \n {}".format(method)
            logger.error(msg)
            raise Exception(msg)
            

        same = True
        layer_iter_1 = self.make_layer_iterator(model=model_1, layers=layers, params=params)           
        layer_iter_2 = self.make_layer_iterator(model=model_2, layers=layers, params=params)           
        
        same = layer_iter_1.framework == layer_iter_2.framework 
        if not same:
            raise Exception("Sorry, models are from different frameworks")
        
        distances = pd.DataFrame()
        data = {}
        ilayer = 0
        try:      
            for layer_1, layer_2 in zip(layer_iter_1, layer_iter_2):
                data['layer_id'] = layer_1.layer_id
                if hasattr(layer_1, 'slice_id'):
                    data['slice_id'] = layer_1.slice_id
                data['name'] = layer_1.name
                data['longname'] = layer_1.longname
                data['method'] = method

                if method in [RAW]:
                    if layer_1.has_weights:
                        has_weights1, W1, has_biases1, b1  = layer_1.get_weights_and_biases()
                        has_weights2, W2, has_biases2, b2  = layer_2.get_weights_and_biases()
                        
                        data['M'] = np.min(W1.shape)
                        data['N'] = np.max(W1.shape)
                        data['delta_W'] = self.matrix_distance(W1, W2, method)

                        if b1 is not None and b2 is not None and len(b1)==len(b2):       
                            data['b_shape'] = b1.shape
                            data['delta_b'] = self.matrix_distance(b1, b2, method)
                        else:
                            data['b_shape'] = UNKNOWN
                            data['delta_b'] = 0
                            
                # THiS should work for ww2x=True|pool=False. but not tested yet
                elif method in [EUCLIDEAN, CKA]:
                    if layer_1.has_weights:
                        W1_mats = layer_1.Wmats
                        W2_mats = layer_2.Wmats
                        
                        data['M'] = np.min(W1_mats[0].shape)
                        data['N'] = np.max(W1_mats[0].shape)
                        data['delta_W'] = 0.0
    
                        data['b_shape'] = UNKNOWN
                        data['delta_b'] = 0.0
                                
                        for W1, W2 in zip(W1_mats,W2_mats):
                            data['delta_W'] += self.matrix_distance(W1, W2, method)
                        data['delta_W'] /= float(len(W1_mats))
                                           
                else:
                    logger.fatal(f"unsupported distance method {method}")

                data_df = pd.DataFrame.from_records(data, index=[ilayer])
                distances = pd.concat([distances, data_df], ignore_index=True)
                ilayer += 1

        except:
            msg = "Oops!"+ str(sys.exc_info()[0])+ "occurred."
            logger.error("Sorry, problem comparing models")
            logger.error(msg)
            raise Exception("Sorry, problem comparing models: "+msg)

        # Reorder the columns so that layer_id and name come first.
        lead_cols = ['method', 'layer_id', 'name', 'delta_W', 'delta_b', 'M', 'N', 'b_shape']
        distances = distances[lead_cols + [c for c in distances.columns if not c in lead_cols]]

        distances.set_index('layer_id', inplace=True)
        avg_dW = np.mean(distances['delta_W'].to_numpy())
        avg_db = np.mean(distances['delta_b'].to_numpy())

        return avg_dW, avg_db, distances
    
    
    
    def combined_eigenvalues(self, Wmats, N, M, n_comp, params=None):
        """Compute the eigenvalues for all weights of the NxM weight matrices (N >= M), 
            combined into a single, sorted, numpy array
    
            Applied normalization and glorot_fix if specified
    
            Assumes an array of weights comes from a conv2D layer and applies conv2d_norm normalization by default
    
            Also returns max singular value and rank_loss, needed for other calculations
         """
    
        if params is None: params = DEFAULT_PARAMS.copy()

        all_evals = []
        max_sv = 0.0
        min_sv = 0.0

        rank_loss = 0
    
        # TODO:  allow user to specify
        normalize = params[NORMALIZE]
        glorot_fix = params[GLOROT_FIX]
        conv2d_norm = params[CONV2D_NORM]  # True
        
        if type(Wmats) is not list:
            logger.debug("combined_eigenvalues: Wmats -> [WMmats]")
            Wmats = [Wmats]
    
        count = len(Wmats)
        for  W in Wmats:
            Q = N / M

            W = W.astype(float)
            logger.debug("Running {} SVD:  W.shape={}  n_comp = {}".format(params[SVD_METHOD], W.shape, n_comp))
            
            # if peft, need to use Truncated SVD
            if n_comp < M:
                sv = svd_values(W, k=n_comp, method=params[SVD_METHOD])
                sv = sv.flatten()
                sv = np.sort(sv)
            else:
                # The head-sized reference calculation uses NumPy float64.
                # Even roundoff in tiny modes can change a nonlinear tail fit.
                if params.get("_attention_core"):
                    sv = np.linalg.svd(W, compute_uv=False)
                else:
                    sv = svd_vals(W, method=params[SVD_METHOD])
                sv = sv.flatten()
                sv = np.sort(sv)[-n_comp:]
                # TODO:  move to PL fit for robust estimator
                # if len(sv) > max_evals:
                #    #logger.info("chosing {} singular values from {} ".format(max_evals, len(sv)))
                #    sv = np.random.choice(sv, size=max_evals)
    
            if params.get("_singular_attention"):
                evals = sv
            elif params[INTRA]:
                evals = sv
                sv  = np.sqrt(sv)
            else:
                evals = sv * sv
            
            #if normalize:
            #    evals = evals / N
    
            #all_evals.extend(evals)
            # hacked this to fix bug
            all_evals = np.concatenate((np.array(all_evals), np.array(evals)))

            
            if params[INVERSE]:
               all_evals = 1.0/np.array(all_evals)
            else:
               all_evals = np.array(all_evals)
    
            if params.get(ENABLE_STATS, True):
                max_sv = np.max([max_sv, np.max(sv)])
                min_sv = np.max([min_sv, np.min(sv)])
                rank_loss += calc_rank_loss(sv, N)

        return np.sort(all_evals), max_sv, min_sv, rank_loss
            
            
    def apply_normalize_Wmats(self, ww_layer, params=None):
        """Normalize the W matrix or Wmats """

        if params is None: params = DEFAULT_PARAMS.copy()
        
        normalize = params[NORMALIZE]
        glorot_fix = params[GLOROT_FIX]
        conv2d_norm = params[CONV2D_NORM]
        
        M = ww_layer.M
        N = ww_layer.N
        rf = ww_layer.rf
        norm = ww_layer.w_norm # shoud be 1.0 unless reset for some reason
        
        Wmats = ww_layer.Wmats
        new_Wmats = []
        
        if type(Wmats) is not list:
            logger.debug("combined_eigenvalues: Wmats -> [WMmats]")
            Wmats = [Wmats]
               
        for  W in Wmats:
            # not really used
            rf_size = ww_layer.conv2d_count
            check, checkTF = self.glorot_norm_check(W, N, M, rf_size) 
            
            if glorot_fix:
                norm = self.glorot_norm_fix(W, N, M, rf_size)
                
            elif conv2d_norm and ww_layer.the_type is LAYER_TYPE.CONV2D:
                # w_norm is reset in slices to fix this
                norm = np.sqrt(ww_layer.conv2d_count/2.0)
                
            if normalize and not glorot_fix:
                norm = 1 / np.sqrt(N)
               
            W = W * norm
            ww_layer.w_norm = norm
            new_Wmats.append(W)
    
        ww_layer.Wmats = new_Wmats

        # TODO: set np linalg norm, <AVG over layers>
        # change from NORM that is computed...
        return ww_layer
                
        
        
    def apply_FFT(self, ww_layer, params=None):
        """compute the 2D fft of the layer weights, take real space part (probably not so useful)"""
                
        layer_id = ww_layer.layer_id
        name = ww_layer.name
       
        if not ww_layer.skippe:
            logger.info("applying 2D FFT on to {} {} ".format(layer_id, name))
            
            Wmats = ww_layer.Wmats
            for iw, W in enumerate(Wmats):
                W = np.real(np.fft.fft2(W))
                ww_layer.Wmats[iw]=W
                
            ww_layer.fft = True
        else:
            logger.info("skipping 2D FFT  for  Layer {} {} ".format(layer_id, name))

            
        return ww_layer 


    
                 
    def apply_esd(self, ww_layer, params=None):
        """run full SVD on layer weight matrices, compute ESD on combined eigenvalues, combine all, and save to layer """
        
        layer_id = ww_layer.layer_id
        name = ww_layer.name
        the_type = ww_layer.the_type
         
        M = ww_layer.M
        N = ww_layer.N
        rf = ww_layer.rf
        
        logger.debug("apply ESD  on Layer {} {} ".format(layer_id, name))
                        
        logger.debug("running SVD on Layer {} {} ".format(layer_id, name))
        logger.debug("params {} ".format(params))
    
        Wmats = ww_layer.Wmats
        n_comp = ww_layer.num_components
                                
        if getattr(ww_layer, "attention_pair", None):
            # The product is still available for statistics and randomization.
            Wmats = [ww_layer.spectral_core * ww_layer.w_norm]
            N = M = n_comp = ww_layer.head_dim
            params = dict(params, _attention_core=True,
                          _singular_attention=ww_layer.spectrum_type == "singular")
        if getattr(ww_layer, "mlp_projection", None) == "joint":
            evals = ww_layer.gram_evals * ww_layer.w_norm**2
            sv = np.sqrt(evals)
            sv_max, sv_min, rank_loss = sv[-1], sv[0], calc_rank_loss(sv, N)
            if params[INVERSE]:
                evals = 1. / evals[::-1]
        else:
            evals, sv_max, sv_min, rank_loss = self.combined_eigenvalues(Wmats, N, M, n_comp, params)
        ww_layer.evals = evals
        if not params.get(ENABLE_STATS, True):
            ww_layer.add_column("num_evals", len(evals))
            return ww_layer
        
        if params[TOLERANCE]:
            tolerance = params[TOLERANCE]
        else:
            tolerance = WEAK_RANK_LOSS_TOLERANCE
        weak_rank_loss = len(evals[evals<tolerance])
     
        ww_layer.add_column("has_esd", True)
        ww_layer.add_column("num_evals", len(evals))
        ww_layer.add_column("sv_max", sv_max)
        ww_layer.add_column("sv_min", sv_min)
        ww_layer.add_column("rank_loss", rank_loss)
        ww_layer.add_column("weak_rank_loss", weak_rank_loss)
        ww_layer.add_column("lambda_max", np.max(evals))

            
        return ww_layer
    
    def apply_random_esd(self, ww_layer, params=None):
        """Randomize the layer weight matrices, compute ESD on combined eigenvalues, combine all,  and save to layer """
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        layer_id = ww_layer.layer_id
        plot_id =  ww_layer.plot_id
        name = ww_layer.name
        the_type = ww_layer.the_type
         
        M = ww_layer.M
        N = ww_layer.N
        rf = ww_layer.rf
        
        logger.debug("apply random ESD  on Layer {} {} ".format(layer_id, name))
                        
        logger.debug("running SVD on Layer {} {} ".format(layer_id, name))
        logger.debug("params {} ".format(params))
    
        Wmats = ww_layer.Wmats
        n_comp = ww_layer.num_components
        # Keep one shuffle with the same number of eigenvalues as the observed ESD.
        if getattr(ww_layer, "spectrum_type", None) == "singular":
            params = dict(params, _singular_attention=True)
        reference_evals = self.random_eigenvalues(Wmats, n_comp, 1, params)
        rand_evals = reference_evals
        if n_comp < 100:
            # The small-layer bulk fit pools five shuffles, including the reference.
            extra_evals = self.random_eigenvalues(Wmats, n_comp, 4, params)
            rand_evals = np.sort(np.concatenate((reference_evals, extra_evals)))
     
        ww_layer.rand_evals = rand_evals
        ww_layer.add_column("max_rand_eval", np.max(rand_evals))

        # measure distance between random and non-random esd
        #  https://medium.com/@sourcedexter/how-to-find-the-similarity-between-two-probability-distributions-using-python-a7546e90a08d
        evals = ww_layer.evals
        if evals is not None and len(evals) > 0:
            # Shuffling can lift the structural null space of a head product.
            if getattr(ww_layer, "attention_pair", None):
                evals = np.pad(evals, (len(reference_evals) - len(evals), 0))
            value = jensen_shannon_distance(evals, reference_evals)
            ww_layer.add_column("rand_distance", value)
            
            # should be very close to bulk_max / lambda_max
            value = np.max(reference_evals)/np.max(evals)
            ww_layer.add_column("ww_softrank", value)

            value = np.max(evals)-np.max(reference_evals)
            ww_layer.add_column("ww_maxdist", value)

        if params[PLOT]:
            self.plot_random_esd(ww_layer, params)
            
        return ww_layer
    
    
    def apply_permute_W(self, ww_layer, params=None, rng=None):
        """Randomize the layer weight matrices by using a deterministic permutation
        This will replace the Wmats ; they can be recovered by apply_unpermute_W()
         """
         
        if params is None: params = DEFAULT_PARAMS.copy()
        
        layer_id = ww_layer.layer_id
        plot_id =  ww_layer.plot_id
        name = ww_layer.name
        
        logger.debug("apply permute W  on Layer {} {} ".format(layer_id, name))                        
        logger.debug("params {} ".format(params))
    
        # Prefer an explicit RNG passed by caller; otherwise fall back to params.
        # This is important for remove_traps(), which may construct a layer-local RNG
        # and pass it directly.
        if rng is None:
            rng = params.get("rng", None)
        Wmats, permute_ids = [], []
        for W in ww_layer.Wmats:
            W, p_ids = permute_matrix(W, rng=rng)
            Wmats.append(W)
            permute_ids.append(p_ids)
                           
        ww_layer.Wmats = Wmats
        ww_layer.permute_ids = permute_ids
        
        return ww_layer
    
    
      
    def apply_unpermute_W(self, ww_layer, params=None):
        """Unpermute the layer weight matrices after the deterministic permutation
        This will replace the Wmats ; only works if applied after  apply_permute_W()
         """
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        layer_id = ww_layer.layer_id
        plot_id =  ww_layer.plot_id
        name = ww_layer.name
        
        logger.debug("apply unpermute W  on Layer {} {} ".format(layer_id, name))                        
        logger.debug("params {} ".format(params))
    
        Wmats = []
        for W, p_ids in zip(ww_layer.Wmats, ww_layer.permute_ids):
            W = unpermute_matrix(W, p_ids)
            Wmats.append(W)
                           
        ww_layer.Wmats = Wmats
        ww_layer.permute_ids = []
        
        return ww_layer
    
    
    def apply_detX(self, ww_layer, params=None, prefix=""):
        """Compute the ERG rank in the normalization of the selected PL fit."""
        if params is None:
            params = DEFAULT_PARAMS.copy()

        plot = params[PLOT]
        if params.get(PL_PACKAGE) in JOINT_POWERLAW_PACKAGES:
            from .WW_sharp_mp import sharp_mp_erg, frobenius_erg

            # The fit has already run. Use its onset, not the smallest
            # posterior-selected eigenvalue or an independently fitted MLE.
            silverstein = params.get(PL_PACKAGE) == SILVERSTEIN_POWERLAW_PACKAGE
            diagnostics = prefix or params[PL_PACKAGE] + "_"
            onset = (getattr(ww_layer, diagnostics + 'population_onset', np.nan)
                     if silverstein else getattr(ww_layer, diagnostics + 'tail_onset',
                                                getattr(ww_layer, prefix + 'xmin', np.nan)))
            k = getattr(ww_layer, prefix + 'num_pl_spikes', -1)
            omit = getattr(ww_layer, diagnostics + 'omitted_top', 0)
            alpha = getattr(ww_layer, prefix + 'alpha', np.nan)
            values = sharp_mp_erg(ww_layer.evals, alpha, onset, k, omit_top=omit)
            values.update(num_ERG_spikes_new=values['num_ERG_spikes'],
                          ERG_gap_new=values['ERG_gap'])
            retained = k + omit if k > 0 and alpha > 1 else np.nan
            values.update(frobenius_erg(ww_layer.evals, retained))
            if silverstein:
                # Sensitivity only: empirical rank cutoff is not a fitted
                # population onset. Neither is an independently derived ERG law.
                empirical = sharp_mp_erg(ww_layer.evals, alpha,
                    getattr(ww_layer, diagnostics + 'empirical_cutoff', np.nan),
                    k, omit_top=omit)
                values.update(ERG_gap_new_empirical_cutoff=empirical['ERG_gap'],
                              num_ERG_spikes_new_empirical_cutoff=empirical['num_ERG_spikes'])
            if plot and np.isfinite(values['detX_num']):
                log_scale = values['sharp_mp_erg_log_scale']
                x = np.asarray(ww_layer.evals, dtype=np.float64)
                log_evals = (np.log(x[x > x.max() * 1e-12]) - log_scale) / np.log(10.)
                log_xmin = (np.log(onset) - log_scale) / np.log(10.)
                log_cut = np.log10(values['detX_val_unrescaled'])
            else:
                plot = False
            if silverstein:
                values['silverstein_erg_log_scale'] = values.pop('sharp_mp_erg_log_scale')
                values['silverstein_erg_retained'] = values.pop('sharp_mp_erg_retained')
        else:
            evals, Wscale = rescale_eigenvalues(ww_layer.evals)
            detX_num, detX_idx = detX_constraint(evals, rescale=False)
            cutoff = evals[detX_idx]
            original = un_rescale_eigenvalues(evals, Wscale)
            spikes = getattr(ww_layer, prefix + 'num_pl_spikes', np.nan)
            gap = detX_num - spikes if getattr(ww_layer, prefix + 'status', None) != FAILED else np.nan
            values = dict(detX_num=detX_num, num_ERG_spikes=detX_num,
                          detX_val=original[detX_idx], detX_val_unrescaled=cutoff)
            if params.get(PL_PACKAGE) is not None:
                values['ERG_gap'] = gap
            if plot:
                log_evals = np.log10(evals[evals > EVALS_THRESH])
                log_cut = np.log10(cutoff)
                xmin = getattr(ww_layer, prefix + 'xmin', -1)
                xmax = getattr(ww_layer, prefix + 'xmax', None)
                log_xmin = np.log10(xmin * np.max(evals) / xmax) if xmin > 0 and xmax else None

        if plot:
            plt.title(f"DetX constraint for {ww_layer.name}")
            plt.xlabel("log10 eigenvalues (norm scaled)")
            plt.hist(log_evals, bins=100)
            plt.axvline(log_cut, color='purple', label=r"detX$=1$")
            if log_xmin is not None:
                plt.axvline(log_xmin, color='red', label=r"PL $\lambda_{min}$")
            plt.legend()
            if params[SAVEFIG]:
                plot_id = f"{ww_layer.plot_id}.{prefix.rstrip('_')}" if prefix else ww_layer.plot_id
                save_fig(plt, "detX", plot_id, params[SAVEDIR])
            plt.show()
            plt.clf()

        _add_fit_columns(ww_layer, params.get(PL_PACKAGE), values, prefix)
        return ww_layer
    
    
    def apply_plot_esd(self, ww_layer, params=None):
        """Plot the ESD on regular and log scale.  Only used when powerlaw fit not called"""
                    
        if params is None: params = DEFAULT_PARAMS.copy()
        
        evals = ww_layer.evals
        name = ww_layer.name
        
        plt.title(name)
        plt.hist(evals, bins=100)
        plt.show(); plt.clf()
        
        plt.title(name)
        plt.hist(np.log10(evals[evals > 0]), bins=100)
        plt.show(); plt.clf()
            
        return ww_layer
    
     
    
 
    @staticmethod
    def set_powerlaw_prefix(params, *, primary=None):
        """Return the column prefix for one fit without modifying its parameters.

        When the default is absent, analyze passes the first selected package
        as primary to preserve the column names of a single explicit fit.
        """
        package = params[PL_PACKAGE]
        if not isinstance(package, str) or package not in POWERLAW_PREFIXES:
            raise ValueError(f"Expected one valid pl_package, got {package!r}")
        if primary is None:
            primary = DEFAULT_POWERLAW_PACKAGE
        if package == primary and not params.get(ALL_PREFIXES, False):
            return ""
        return POWERLAW_PREFIXES[package]

    def apply_powerlaw(self, ww_layer, params=None, prefix=""):
        """Fit one estimator to the spectrum already computed for this layer."""
        if params is None: params = DEFAULT_PARAMS.copy()
        
        evals = ww_layer.evals
        layer_id = ww_layer.layer_id
        plot_id = f"{ww_layer.plot_id}.{prefix.rstrip('_')}" if prefix else ww_layer.plot_id

        xmin = None  # TODO: allow other xmin settings
        xmax = params[XMAX]#issue  199np.max(evals)
        plot = params[PLOT]
        sample = False  # TODO:  decide if we want sampling for large evals       
        sample_size = None

        savefig = params[SAVEFIG]
        savedir = params[SAVEDIR]

        fix_fingers =  params[FIX_FINGERS]
        xmin_max = params[XMIN_MAX]
        max_fingers =  params[MAX_FINGERS]
        finger_thresh = params[FINGER_THRESH]
        
        layer_alias = self._preferred_layer_name(ww_layer)
        layer_name = self._append_longname(f"Layer {plot_id}", layer_alias)
        
        fit_type =  params[FIT]
        pl_package = params[PL_PACKAGE]
        fit_options = {}
        sharp_mp_details = {}
        if pl_package in JOINT_POWERLAW_PACKAGES:
            # A pooled or partial spectrum is not the ESD of a single matrix.
            mats = ww_layer.Wmats
            shape = np.shape(mats[0]) if isinstance(mats, list) and len(mats) == 1 else ()
            if getattr(ww_layer, "attention_pair", None):
                shape = ww_layer.spectral_core.shape
            elif getattr(ww_layer, "mlp_projection", None) == "joint":
                shape = (ww_layer.N, ww_layer.M)
            details_key = ('silverstein_details' if pl_package == SILVERSTEIN_POWERLAW_PACKAGE
                           else 'sharp_mp_details')
            if pl_package == SILVERSTEIN_POWERLAW_PACKAGE:
                # Shared diagnostics were computed once before any clipping trial.
                fit_options['include_spectral'] = False
                fit_options['silverstein_init'] = params.get('silverstein_init')
                fit_options['silverstein_objective'] = params.get('silverstein_objective', 'cdf')
                fit_options['silverstein_fix_alpha'] = params.get('silverstein_fix_alpha', False)
                fit_options['silverstein_onset_l2'] = params.get('silverstein_onset_l2', 0.)
            fit_options.update(matrix_shape=shape, pl_backend=params.get(PL_BACKEND, 'cpu'),
                               **{details_key: sharp_mp_details})

        alpha, Lambda, xmin, xmax, D, sigma, num_pl_spikes, num_fingers, raw_alpha, status, warning = \
            self.fit_powerlaw(evals, xmin=xmin, xmax=xmax, plot=plot, layer_name=layer_name, layer_id=layer_id, \
                              plot_id=plot_id, sample=sample, sample_size=sample_size, savedir=savedir, savefig=savefig,  \
                              fix_fingers=fix_fingers, xmin_max=xmin_max, max_fingers=max_fingers, finger_thresh=finger_thresh, \
                              fit_type=fit_type, pl_package=pl_package, **fit_options)

        fields = dict(alpha=alpha, xmin=xmin, xmax=xmax, D=D, sigma=sigma,
                      num_pl_spikes=num_pl_spikes)
        fields.update(sharp_mp_details)
        if fit_type in (TPL, TRUNCATED_POWER_LAW, E_TPL):
            fields["Lambda"] = Lambda
        if fix_fingers == CLIP_XMAX:
            fields.update(num_fingers=num_fingers, raw_alpha=raw_alpha)
        fields.update(status=status, warning=warning)
        _add_fit_columns(ww_layer, pl_package, fields, prefix)
        return ww_layer

    def make_delta_layer_iterator(self, base_model, model=None, filters=[], params=None, Iterator_Class=WWLayerIterator):
        """make an iterator that takes returns the model weights (and biases) - base nmodel weights (and baises)"""
  
        framework = self.infer_framework(model)
        base_framework = self.infer_framework(base_model)
        
        delta_iter = WWDeltaLayerIterator(base_model=base_model, base_framework=base_framework, model=model, framework=framework, filters=filters, params=params, Iterator_Class=Iterator_Class)
        return delta_iter
    
    
    def make_peft_layer_iterator(self, base_model, model=None, filters=[], params=None, Iterator_Class=WWLayerIterator):
        """make an iterator that re-works the LORA A abd B layers to analyze with weightwatcher """
  
        framework = self.infer_framework(model)
        base_framework = self.infer_framework(base_model)
        
        peft_iter = WWDeltaLayerIterator(model=model, framework=framework, filters=filters, params=params, Iterator_Class=Iterator_Class)
        return peft_iter
    
    

    def make_layer_iterator(self, model=None, layers=[], params=None, base_model=None):
        """Constructor for the Layer Iterator; See analyze(...)
         """
         
        if params is None: params = DEFAULT_PARAMS.copy()
        self.set_model_(model, base_model=base_model)
            
        logger.info("params {}".format(params))
        if not WeightWatcher.valid_params(params):
            msg = "Error, params not valid: \n {}".format(params)
            logger.error(msg)
            raise Exception(msg)
        params = self.normalize_params(params)

        #stacked = params['stacked']
        intra = params[INTRA]
        pool = params[POOL]
        stacked = params[STACKED]
        peft = params[PEFT]
        
        layer_iterator = None
        
        if params.get("attention_blocks"):
            from .attention import WWAttentionBlockIterator
            if (stacked or intra or peft or not pool or base_model is not None
                    or params.get("include_moe_experts") or params.get(FFT)):
                raise ValueError("attention_blocks requires the standard pooled layer iterator "
                                 "without intra, stacked, peft, base_model, FFT or MoE expansion")
            return WWAttentionBlockIterator(self.model, self.framework, params, layers)

        if stacked:
            logger.info("Using Stacked Iterator (experimental)")
            Iterator_Class = WWStackedLayerIterator
        elif intra:
            logger.info("using Intra layer Analysis (experimental)")
            Iterator_Class = WWIntraLayerIterator    
        elif peft:
            logger.info("using PEFT LORA layer Analysis (experimental)")
            Iterator_Class = WWPeftLayerIterator 
        elif not pool:
            logger.info("Pooling eigenvalues, Using weightwatcher 0.2x style layer and slice iterator")
            Iterator_Class = WW2xSliceIterator 
        else:
            Iterator_Class = WWLayerIterator 
        
   
        if base_model is None:
            logger.info(f"Using {Iterator_Class} ")
            layer_iterator = Iterator_Class(self.model, self.framework, filters=layers, params=params)    
        else:
            logger.info(f"Using Delta Layer Iterator with base_model = {base_model} and class = {Iterator_Class} ")
            layer_iterator = self.make_delta_layer_iterator(base_model, model=model, filters=layers, params=params, Iterator_Class=WWLayerIterator)
            
        return layer_iterator
    
    
    def vector_metrics(self, vectors=None, params=None): 
        """Analyze arbitrary vectors using random matrix theory RMT and report vector metrics
        
        Parameters
        ----------
        
        vectors:  a single numpy vector, list of vectors, or an (NxM)  numpy array
                  if a numpy array, expects N vectors of length M
        
        Returns
        ----------
        
        metrics dataframe with columns 
        (as described in the JMLR paper:  https://jmlr.org/papers/v22/20-410.html)
        
        """
        
        if params is None: params = DEFAULT_PARAMS.copy()

        df = pd.DataFrame(columns=["length", "entropy", "discrete_entropy", "localization_ratio", "participation_ratio"])

        if not WeightWatcher.valid_vectors(vectors):
            logger.warning("vectors not specified correctly, returning -1")
            return -1

        for iv, vec in enumerate(self.iterate_vectors(vectors)):
            df.loc[iv] = None
            df.at[iv, "length"] = len(vec)
            df.at[iv, "entropy"] = vector_entropy(vec)
            df.at[iv, "discete_entropy"] = discrete_entropy(vec)
            df.at[iv, "localization_ratio"] = localization_ratio(vec)
            df.at[iv, "participation_ratio"] = participation_ratio(vec)

        return df




    def iterate_vectors(self, vectors):
        """vectors may be a single vector, list of vectors, or a numoy array"""

        if isinstance(vectors, np.ndarray) and len(vectors.shape) > 1:
            # vectors is a numpy array, so iterate over rows
            # Get the number of rows and columns in the array
            num_rows, num_cols = vectors.shape

            # Iterate over the rows in the array
            for i in range(num_rows):
                # Get the current row
                row = vectors[i, :]
                yield row
            
        elif isinstance(vectors, list):
            # vectors is a list of numpy vectors
            for i, vec in enumerate(vectors):
                yield vec

        else:
            # vectors is a single numpy vector
            yield vectors

    @staticmethod
    def valid_vectors(vectors):
        """Returns true if the input is 1 or more numpy vectors, 
        either as  a single vector, a list of vectors, or a numpy array of vectors, 
        and returns false otherwise"""

        if isinstance(vectors, np.ndarray):
            # vectors is a numpy array, so we will flatten it to a list
            vectors = vectors.flatten()
            
        if isinstance(vectors, list):
            # vectors is a list of numpy vectors
            for vec in vectors:
                if not isinstance(vec, np.ndarray):
                    # at least one element of the list is not a numpy vector
                    return False
        elif not isinstance(vectors, np.ndarray):
            # vectors is not a single numpy vector or a list of numpy vectors
            return False
                    
        # vectors is a single numpy vector or a list of numpy vectors
        return True
        

    def analyze(self, model=None, layers=[], 
                min_evals=DEFAULT_MIN_EVALS, max_evals=DEFAULT_MAX_EVALS,
                min_size=None, max_size=None, max_N=DEFAULT_MAX_N,
                glorot_fix=False,
                plot=False, randomize=False,  
                savefig=DEF_SAVE_DIR,
                mp_fit=False, conv2d_norm=True,  
                ww2x=DEFAULT_WW2X, pool=DEFAULT_POOL,
                conv2d_fft=False, fft=False, 
                deltas=False, intra=False, vectors=False, channels=None, 
                stacked=False,
                fix_fingers=False, xmin_max = None,  max_fingers=DEFAULT_MAX_FINGERS, finger_thresh=DEFAULT_FINGER_THRESH,
                fit=PL, sparsify=True, 
                detX=False,
                ERG=False,
                svd_method=FAST_SVD,
                tolerance=WEAK_RANK_LOSS_TOLERANCE,
                start_ids=DEFAULT_START_ID,
                pl_package=DEFAULT_POWERLAW_PACKAGE,
                xmax=DEFAULT_XMAX,
                base_model=None,
                peft = DEFAULT_PEFT,
                inverse = False,
                include_moe_experts=False,
                vector_entropy_thresholds=None,
                traps=False,
                pl_backend='cpu',
                silverstein_init=None,
                silverstein_objective='cdf',
                silverstein_fix_alpha=False,
                silverstein_onset_l2=0.,
                all_prefixes=False,
                enable_stats=True,
                tail_stats=False,
                attention_blocks=False, attention_spectrum="squared",
                num_heads=None, num_kv_heads=None, attention_rotation=None,
                mlp_blocks=None, model_average="auto"
                ):
        """
        Analyze the weight matrices of a model.

        attention_blocks=True exposes separate Q, K, V, O matrices, then OV and QK
        per head. Recognized MLPs follow with their native factors and one
        synthetic joint covariance layer. mlp_blocks=False disables MLP expansion.
        model_average="auto" selects effective_rank for block scans and legacy
        otherwise. Override with "legacy" to average only ordinary rows. The
        choice is stored with the DataFrame and can be changed in get_summary().
        Fit-only block scans retain energy_effective_rank for re-aggregation.
        Block names and IDs are shared. Layer IDs are assigned before filtering.
        attention_spectrum selects "squared" (default) or experimental "singular"
        units for those rows only. num_heads and num_kv_heads override metadata.
        attention_rotation optionally inserts an orthogonal matrix between the
        factors. Supply a matrix or a function of (block_id, head_id, pair, head_dim).

        Parameters
        ----------
        
        layers:
            List of layer ids. If empty, analyze all layers (default)
            If layer ids < 0, then skip the layers specified
            All layer ids must be > 0 or < 0
            
        min_evals:  int, default=10, NOT 0
            Minimum number of evals (M*rf) 
            
        max_evals:  int, default=15000
            Maximum number of evals (N*rf) (0 = no limit)
            
        max_Ns:  int, default=50000
            Maximum N, largest size of matrix
            
        #removed
        normalize:  bool, default: True
            Normalize the X matrix. Usually True for Keras, False for PyTorch.
            Ignored if glorot_norm is set
            
        glorot_fix:  bool, default: False
            Adjust the norm for the Glorot Normalization.
              
    
        mp_fit:  bool, default: False
            Compute the best Marchenko-Pastur fit of each weight matrix ESD
            For square matrices, also applies the Quarter-Circle (QC) law
            
        randomize:  bool, default: False
            Randomizes the W matrices, plots the ESD and fits to the MP distribution
            Attempts to find Correlation Traps by computing the number of spikes for the randomized ESD

        traps: bool, default: False
            Alias for randomize. Setting either option to True enables correlation trap detection.

        ww2x:  bool, default: False (deprecated)
            Use weightwatcher version 0.2x style iterator, which slices up Conv2D layers in N=rf matrices
            This option is deprecated, please use pool = not ww2x
            
        conv2d_fft:  (deprecated)
            For Conv2D layers, apply FFT to the kernels.  O
            
            
        pool: bool, default: True
            For layers with multiple matrices (like COnv2D layers), pools the eigenvalues beforer running the  analysis
            
        fft:  (experimental)
            For Conv2D layers, apply the FFT method to the inpuyt/output maps (weight matrices) 
            Can be used with or without pooling
                
            
        savefig:  string,  default: 
            Save the figures generated in png files.  Default: save to ww-img
            If set to a folder name, creates and saves the imafes to this folder (i.e. savefig="images")
            
        rescale:  #deprecated, always True
            Rescale the ESDs when computing the MP fits (experimental should always be True
            N/A yet: rescales the plots back to the original scale
            
        deltaEs:  bool, default: False
            Compute and plot the deltas of the eigenvalues; only works if plot=True. 
            Plots both as a sequence of deltaEs and a histogram (level statistics
            
        channels: None | 'first' | 'last'
            re/set the channels from the default for the framework
            
        vectors:  bool, default: False
            Summarize entropy, localization and participation for paired left
            and right singular vectors. This requires a reduced SVD per matrix.

        vector_entropy_thresholds: optional mapping
            With vectors=True, count modes strictly above the supplied 'u'
            and/or 'v' cutoffs in nats, overall and in each fitted region.
            
        stacked:   bool, default: False  (experimental)
            Stack all the weight matrices into a single Layer, and analyze
            Can be very slow.
            
        fix_fingers: False | True | 'clip_xmax' | 'xmin_peak', default: False
            True selects 'clip_xmax'. Refit after omitting leading eigenvalues
            and return raw_alpha and num_fingers. Use 'xmin_peak' only with
            pl_package='powerlaw'. Joint fits estimate the onset automatically.

        xmin_max: optional upper bound for 'xmin_peak'.

        max_fingers: maximum number of leading modes to try (default 10).
        finger_thresh: accept the first drop in alpha strictly greater than
            this value (default 1.0). Leave xmax unset for automatic clipping.

        fit:  string, default: 'PL'
            PL (power_law) or TPL (truncated_power_law), E_TPL (extended TPL)
            In principle, we could return both, alpha and the TPL alpha, Lambda
            
        intra:  bool, default: False 
            Analyze IntraLayer Correlations
            Experimental option
            
        sparsify:  bool, default: True 
            only relevant for intra
            applies sparsify transformation to simulate ReLu(s) between layers
            maybe we don't want for certain transformer layers ?
            
        detX:  bool, default: False 
            compute the Trace Log Norm / DetX=1 constraint, and plot if plot True

        ERG: bool, default: False
            Alias for detX. If ERG=True, detX is set to True.

        svd_method:  string, default: 'fast'
            Must be one of "fast" or "accurate". Determines the method by which eigenvalues are calcualted.
            
        tolerance: float, default 0.000001
            sets 'weak_rank_loss' = number of  eigenvalues <= tolerance
          
        params:  N/A yet
            a dictionary of default parameters, which can be set but will be over-written by 

        start_ids:  0 (default) | 1
           Start layer id counter at 0 or 1
           Only can be reset for PyTorch models, used when the layer_id=0 is undesirable
           
        pl_package: 'ww' (default) | 'sharp_mp' | 'powerlaw' | 'silverstein' | sequence | None
           None skips all power-law fits and their dependent columns.
           'sharp_mp' fits the MP bulk and Pareto tail together using Slope-MP.
           It requires one complete matrix ESD (at least 12 positive modes)
           and estimates the tail onset and effective MP aspect ratio jointly.
           With ERG=True or detX=True, sharp_mp uses the first downward
           trace-log crossing at scale xmin * exp(1 / (alpha - 1)).
           'silverstein' fits a correlated population covariance density;
           alpha and population onset are latent population parameters.
           Both joint fits report old and new ERG gaps when enabled.
           Use 'ww' for the default maximum likelihood estimator (MLE),
           including pooled convolution spectra. Both joint fits allow
           fix_fingers=True or 'clip_xmax' and manual xmax separately.
           Use 'powerlaw' for truncated power laws.
           Pass a list, tuple or 1D array such as ['ww', 'sharp_mp', 'silverstein'] to reuse the
           layer spectrum. The configured default keeps its original columns
           and sets vector cutoffs when selected, otherwise the first fit does.
           Each fit applies its own finger correction.
        all_prefixes: bool, default False
           Label every fit, including the default, using POWERLAW_PREFIXES.
           Shared layer fields keep their original names.
        enable_stats: bool, default True
           Report weight mean, population variance, excess kurtosis and shared
           spectral statistics. False skips those calculations. With pl_package=None
           and no other analysis requested, return layer metadata without an SVD.
        tail_stats: bool, default False
           Reserved for future weight-tail diagnostics. Either value has no effect.

        silverstein_init: 'full_ad', a mapping or a JSON object. Slope-MP supplies
            missing alpha, fraction, scale (eigenvalue units) and onset_ratio.
            'full_ad' instead selects one start using a full-spectrum
            Anderson-Darling grid on CPU. Set local_search in a mapping
            to enable or disable nearby starts.
        silverstein_objective: 'cdf' (default) or 'joint' (CDF plus log spacings).
            Select the best valid start by conditional KS on the upper tenth.
        silverstein_fix_alpha: hold the initial exponent fixed while fitting
            the population fraction, scale and onset.
        silverstein_onset_l2: optional nonnegative penalty weight on log(onset/scale)
            squared per retained eigenvalue. Defaults to zero.
        pl_backend: 'cpu' (default) | 'gpu' | 'tpu' | 'auto' | 'jax_cpu'
           Fit objective/Jacobian device for the two joint estimators, independent
           of svd_method. JAX is optional; explicit devices never silently fall back.
           
        xmax: None | -1 | -2 ... |  'force'
           Use 'force' only with pl_package='powerlaw'.
           if an int (-1, -2), ignores the top N eigenvalues
           
           With Slope-MP, leave xmax unset or omit leading modes by count.
           
           Setting to 'force' may cause the powerlw fits to find undesirable local minima, which can induce fingers
           
        base_model:  None | same model with different weights and biases
            if specified, the base model weights and biases are subtracted from the model
            used for analyzing fine-tuned LLMs, or just looking at the deltas (i.e from init) during training
            
        peft: set to True if using an PEFT / LORA fine-tuned model
        
        inverse:  compute the inverse ESD
        include_moe_experts: include ERGO-style packed expert, shared expert and router
            projections in safetensors checkpoints, with one dense layer per matrix.
           
        """
        
        average_method = resolve_model_average(model_average, attention_blocks)
        if min_size or max_size:
            logger.warning("min_size and max_size options changed to min_evals, max_evals, ignored for now")     
        
        
        if ww2x:
            logger.warning("WW2X option deprecated, reverting too POOL=False")
            ww2x=False
            pool=False
            
        if ERG:
            detX = True

        params=DEFAULT_PARAMS.copy()
        if include_moe_experts:
            params["include_moe_experts"] = True
        
        if (attention_blocks or mlp_blocks is not None or attention_spectrum != "squared"
                or num_heads is not None or num_kv_heads is not None or attention_rotation is not None):
            from .attention import configure
            configure(params, attention_blocks, attention_spectrum, num_heads, num_kv_heads,
                      attention_rotation, metadata=False, mlp_blocks=mlp_blocks)
        params[MIN_EVALS] = min_evals 
        params[MAX_EVALS] = max_evals
        params[MAX_N] = max_N
        
        params[PLOT] = plot
        params[RANDOMIZE] = randomize or traps
        params[MP_FIT] = mp_fit
        #params[NORMALIZE] = normalize   #removed 0.6.5
        params[GLOROT_FIT] = glorot_fix
        params[CONV2D_NORM] = conv2d_norm
        
        params[POOL] = pool  
        #deprecated
        params[WW2X] = ww2x   
        params[CONV2D_FFT] = conv2d_fft

        #experimental
        params[FFT] = fft

        params[DELTA_ES] = deltas 
        params[INTRA] = intra 
        params[CHANNELS_STR] = channels
        params[LAYERS] = layers
        params[VECTORS] = vectors
        if vectors:
            params['vector_entropy_thresholds'] = _vector_thresholds(vector_entropy_thresholds)
        params[STACKED] = stacked
        params[FIX_FINGERS] = fix_fingers
        params[XMIN_MAX] = xmin_max
        params[MAX_FINGERS] = max_fingers
        params[FINGER_THRESH] = finger_thresh

        params[FIT] = fit
        params[SPARSIFY] = sparsify
        params[DETX] = detX
        params[SVD_METHOD] = svd_method
        params[TOLERANCE] = tolerance
        params[START_IDS] = start_ids


        params[SAVEFIG] = savefig
        #params[SAVEDIR] = savedir
        
        params[PL_PACKAGE] = pl_package
        params[ALL_PREFIXES] = all_prefixes
        params[ENABLE_STATS] = enable_stats
        params[TAIL_STATS] = tail_stats
        params[PL_BACKEND] = pl_backend
        params['silverstein_init'] = silverstein_init
        params['silverstein_objective'] = silverstein_objective
        params['silverstein_fix_alpha'] = silverstein_fix_alpha
        params['silverstein_onset_l2'] = silverstein_onset_l2
        params[XMAX] = xmax
        
        params[PEFT] = peft
        params[INVERSE] = inverse
        if not WeightWatcher.valid_params(params, raise_on_error=True):
            raise ValueError("Error, params not valid. See the preceding validation messages.")
        params = self.normalize_params(params)
        packages = _powerlaw_packages(pl_package)
        # The iterator validates its scalar package again. Pass method-specific
        # options only to that estimator, even when it runs as an additional fit.
        primary = next(iter(packages), None)
        if DEFAULT_POWERLAW_PACKAGE in packages:
            primary = DEFAULT_POWERLAW_PACKAGE
        fit_params_by_package = {pkg: {**params, PL_PACKAGE: pkg} for pkg in packages}
        for package, fit_params in fit_params_by_package.items():
            if package != SILVERSTEIN_POWERLAW_PACKAGE:
                fit_params.pop('silverstein_init', None)
            elif silverstein_init is not None:
                from .WW_silverstein import validate_init
                fit_params['silverstein_init'] = validate_init(silverstein_init)
        params = fit_params_by_package.get(primary, params)
        prefixes = {pkg: self.set_powerlaw_prefix(opts, primary=primary)
                    for pkg, opts in fit_params_by_package.items()}
        primary_prefix = prefixes.get(primary, "")
        fits = [(opts, prefixes[pkg]) for pkg, opts in fit_params_by_package.items()]
        self.set_model_(model, base_model)

        # Vectors have their own reduced SVD. The reserved tail_stats flag
        # never requests a spectrum or loads the weights of a metadata-only layer.
        needs_esd = (enable_stats or bool(fits) or params[MP_FIT] or params[RANDOMIZE]
                     or params[DETX] or params[PLOT])
        if attention_blocks:
            params["attention_metadata"] = not (needs_esd or vectors)
            # Only entry statistics, full-space vectors and weight shuffles
            # require the dense matrix. All fits use a head-sized QR core.
            params["attention_full_product"] = bool(enable_stats or vectors or
                                                    params[RANDOMIZE] or glorot_fix)
        if include_moe_experts and not (needs_esd or vectors):
            params["describe_moe_metadata"] = not (intra or stacked or peft or self.base_model is not None)
        layer_iterator = self.make_layer_iterator(model=self.model, layers=layers, params=params, base_model=self.base_model)     
        
        details = pd.DataFrame(columns=[])

        for ww_layer in layer_iterator:
            if not ww_layer.skipped and ww_layer.has_weights:
                logger.debug("LAYER: {} {}  : {}".format(ww_layer.layer_id, ww_layer.the_type, type(ww_layer.framework_layer)))
                
                if enable_stats:
                    self.apply_weight_statistics(ww_layer, params)
                if needs_esd or vectors:
                    self.apply_normalize_Wmats(ww_layer, params)
                    if params[FFT]:
                        self.apply_FFT(ww_layer, params)
                if needs_esd:
                    self.apply_esd(ww_layer, params)
                else:
                    ww_layer.add_expected_num_evals(pool, conv2d_fft)

                if ww_layer.evals is not None:
                    if enable_stats:
                        self.apply_spectral_methods(ww_layer, params)
                        log_scale = ww_layer.log_spectral_norm
                    elif fits:
                        if attention_blocks:
                            gram = ww_layer.evals
                            if getattr(ww_layer, "spectrum_type", None) == "singular":
                                gram = np.square(gram)
                            ww_layer.add_column("energy_effective_rank",
                                                spectral_rank_metrics(gram)["energy_effective_rank"])
                        # alpha_weighted belongs to the fit even with shared stats off.
                        largest = np.max(ww_layer.evals)
                        log_scale = np.log10(largest) if largest > 0 else np.nan
                    if not fits and params[PLOT]:
                        self.apply_plot_esd(ww_layer, params)
                    for fit_params, prefix in fits:
                        self.apply_powerlaw(ww_layer, fit_params, prefix=prefix)
                        _add_alpha_metrics(ww_layer, log_scale, prefix)
                    if params[MP_FIT]:
                        logger.debug("MP Fitting Layer: {} {} ".format(ww_layer.layer_id, ww_layer.name)) 
                        self.apply_mp_fit(ww_layer, random=False, params=params)

                    if params[DELTA_ES] and params[PLOT]:
                        logger.debug("Computing and Plotting Deltas: {} {} ".format(ww_layer.layer_id, ww_layer.name)) 
                        self.apply_plot_deltaEs(ww_layer, random=False, params=params, prefix=primary_prefix)
                    
                    if params[RANDOMIZE]:# params['mp_fit']:
                        logger.debug("Randomizing Layer: {} {} ".format(ww_layer.layer_id, ww_layer.name))
                        self.apply_random_esd(ww_layer, params)
                        logger.debug("MP Fitting Random layer: {} {} ".format(ww_layer.layer_id, ww_layer.name)) 
                        self.apply_mp_fit(ww_layer, random=True, params=params)

                        if params[DELTA_ES] and params[PLOT]:
                            logger.debug("Computing and Plotting Deltas: {} {} ".format(ww_layer.layer_id, ww_layer.name))
                            self.apply_plot_deltaEs(ww_layer, random=True, params=params)
                        
                    if params[DETX]:
                        logger.debug("Finding detX constaint: {} {} ".format(ww_layer.layer_id, ww_layer.name)) 
                        # The Frobenius-normalized rank exists without a tail fit.
                        for fit_params, prefix in fits or [(params, "")]:
                            self.apply_detX(ww_layer, params=fit_params, prefix=prefix)

                if params[VECTORS]:
                    self.apply_analyze_eigenvectors(ww_layer, params=params, prefix=primary_prefix)

                data = pd.DataFrame.from_records(ww_layer.get_row() , index=[0])
                details = pd.concat([details,data], ignore_index=True)

        # Reorder the columns so that layer_id and name come first.
        if len(details) > 0:
            lead_cols = ["layer_id", "name"]
            details = details[lead_cols + [c for c in details.columns if not c in lead_cols]]

        if attention_blocks:
            details.attrs["model_average"] = average_method
        self.details = details
        return details
    
    def get_details(self):
        """get the current details, created by analyze"""
        return self.details



    def randomize_model(self, model=None, layers=[], rng=None, return_state=True, pool=True,
                        start_ids=DEFAULT_START_ID, svd_method=FAST_SVD, base_model=None, peft=DEFAULT_PEFT):
        import copy, hashlib
        from .RMT_Util import permute_matrix

        source_model = model if model is not None else self.model
        randomized_model = copy.deepcopy(source_model)
        self.set_model_(randomized_model, base_model)
        params = DEFAULT_PARAMS.copy()
        params[POOL] = pool
        params[LAYERS] = layers
        params[START_IDS] = start_ids
        params[SVD_METHOD] = svd_method
        params[PEFT] = peft
        params["rng"] = remove_traps_ops._normalize_trap_rng(rng=rng)
        params = self.normalize_params(params)

        permuted_ids = {}
        trap_state = {"already_randomized": True, "permuted_ids": permuted_ids, "layers": {}}
        trap_state["randomize_params"] = {
            "layers": list(layers or []),
            "pool": bool(pool),
            "start_ids": start_ids,
            "svd_method": svd_method,
        }
        layer_iterator = self.make_layer_iterator(model=self.model, layers=layers, params=params, base_model=self.base_model)
        for ww_layer in layer_iterator:
            if ww_layer.skipped or not ww_layer.has_weights or len(ww_layer.Wmats) != 1:
                continue
            self.apply_normalize_Wmats(ww_layer, params)
            W = np.asarray(ww_layer.Wmats[0])
            W_perm, p_ids = permute_matrix(W, rng=params.get("rng"))
            pids = np.asarray(p_ids, dtype=int).copy()
            ww_layer.Wmats = [W_perm]
            ww_layer.permute_ids = [pids]
            lid = int(ww_layer.layer_id)
            permuted_ids[lid] = pids
            fp = hashlib.sha1(pids.tobytes()).hexdigest()
            trap_state["layers"][lid] = {"layer_id": lid, "permuted_ids": pids, "permute_fingerprint": fp, "already_randomized": True}
            self.replace_layer_weights(ww_layer.layer_id, ww_layer.framework_layer, W_perm)
            trace_event("randomize_model_layer", phase="randomize_model", layer_id=lid, layer_name=ww_layer.name, matrix_shape=tuple(W_perm.shape), dtype=str(W_perm.dtype))

        return (randomized_model, trap_state) if return_state else (randomized_model, permuted_ids)

    def analyze_traps(self, model=None, layers=[],
                min_evals=DEFAULT_MIN_EVALS, max_evals=DEFAULT_MAX_EVALS,
                min_size=None, max_size=None, max_N=DEFAULT_MAX_N,
                glorot_fix=False,
                plot=False, savefig=DEF_SAVE_DIR,
                conv2d_norm=True,
                ww2x=DEFAULT_WW2X, pool=DEFAULT_POOL,
                conv2d_fft=False, fft=False, channels=None,
                svd_method=FAST_SVD,
                start_ids=DEFAULT_START_ID,
                base_model=None,
                peft=DEFAULT_PEFT,
                rng=None,
                trap_burden=False,
                trap_burden_variant="top5",
                top_sector_l=1,
                randomized_model=None,
                trap_state=None,
                return_artifacts=True,
                permuted_ids=None,
                trap_burden_mode="fast",
                compute_original_basis=None,
                compute_full_bulk_reference=None,
                bulk_mode_sample=10,
                compute_original_trap_svd=None,
                return_bulk_ids=False,
                bulk_only=False,
                trap_only=False,
                max_bulk_modes_per_layer=None,
                bulk_sampling_seed=None,
                bulk_sampling_strategy="all",
                allow_bulk_without_mp_edges=False):
        """Analyze randomized correlation traps and return one row per trap.

        This method follows the randomized/permuted trap workflow:
        (1) normalize each selected layer matrix as in ``analyze()``,
        (2) compute the original ESD for the true layer matrix,
        (3) deterministically permute matrix entries, fit MP bulk on the permuted ESD,
        (4) identify trap modes beyond the MP bulk edge,
        (5) isolate each trap as a rank-1 matrix in permuted space,
        (6) unpermute trap-only matrices back to original space and analyze trap vectors.

        Returns a pandas DataFrame containing one row per detected trap.
        This routine does not run any power-law fitting.

        Parameters
        ----------
        rng : None, int, or numpy.random.RandomState
            Optional random source used for reversible trap permutations.
            Passing the same seed/object makes trap detection reproducible across runs.
        trap_burden_mode : {"fast", "full"}
            The default fast mode reuses the permuted basis. Full mode restores
            the original matrix and compares its singular vectors with those
            of each unpermuted trap.
        """

        if model is not None and randomized_model is not None:
            raise ValueError("Pass either model or randomized_model, not both")
        if (return_artifacts or trap_state is not None or permuted_ids is not None) and randomized_model is None:
            raise ValueError("cached trap artifact analysis requires randomized_model; call randomize_model(..., return_state=True) first")

        from . import trap_analysis
        return trap_analysis.analyze_traps(
            self,
            model=randomized_model if randomized_model is not None else model,
            layers=layers,
            min_evals=min_evals,
            max_evals=max_evals,
            min_size=min_size,
            max_size=max_size,
            max_N=max_N,
            glorot_fix=glorot_fix,
            plot=plot,
            savefig=savefig,
            conv2d_norm=conv2d_norm,
            ww2x=ww2x,
            pool=pool,
            conv2d_fft=conv2d_fft,
            fft=fft,
            channels=channels,
            svd_method=svd_method,
            start_ids=start_ids,
            base_model=base_model,
            peft=peft,
            rng=rng,
            trap_burden=trap_burden,
            trap_burden_variant=trap_burden_variant,
            top_sector_l=top_sector_l,
            trap_state=trap_state,
            return_artifacts=return_artifacts,
            permuted_ids=permuted_ids,
            already_randomized=(randomized_model is not None),
            trap_burden_mode=trap_burden_mode,
            compute_original_basis=compute_original_basis,
            compute_full_bulk_reference=compute_full_bulk_reference,
            bulk_mode_sample=bulk_mode_sample,
            compute_original_trap_svd=compute_original_trap_svd,
            return_bulk_ids=return_bulk_ids,
            bulk_only=bulk_only,
            trap_only=trap_only,
            max_bulk_modes_per_layer=max_bulk_modes_per_layer,
            bulk_sampling_seed=bulk_sampling_seed,
            bulk_sampling_strategy=bulk_sampling_strategy,
            allow_bulk_without_mp_edges=allow_bulk_without_mp_edges,
        )

    def analyze_bulk_modes(self, bulk_ids_by_layer=None, layers=None, randomized_model=None, trap_state=None, **kwargs):
        df, out_state = self.analyze_traps(
            randomized_model=randomized_model,
            layers=layers or [],
            trap_state=trap_state,
            return_artifacts=True,
            return_bulk_ids=True,
            **kwargs,
        )
        bulk_df = df[df["mode_type"] == "bulk"].copy()
        if bulk_ids_by_layer:
            keep = []
            for lid, ids in bulk_ids_by_layer.items():
                keep.append((bulk_df["layer_id"].astype(int) == int(lid)) & (bulk_df["bulk_id"].astype(float).isin([int(i) for i in ids])))
            if keep:
                mask = keep[0]
                for m in keep[1:]:
                    mask = mask | m
                bulk_df = bulk_df[mask]
        bulk_df["trap_index"] = np.nan
        bulk_df["trap_id"] = np.nan
        bulk_df["ablation_type"] = "bulk"
        return bulk_df

    def _trap_result_columns(self):
        return [
            "layer_id", "name", "longname", "layer_type", "N", "M", "rf", "Q",
            "trap_index", "perm_mode_index", "sigma_perm", "eval_perm",
            "mp_bulk_max", "mp_bulk_min", "sigma_mp", "num_spikes",
            "rank1_mass_after_unpermute", "sigma_trap_top",
            "left_top_mode", "right_top_mode", "left_top_mass", "right_top_mass",
            "left_overlap_entropy", "right_overlap_entropy", "left_overlap_ipr", "right_overlap_ipr",
            "top_5_mass", "top_10_mass",
            "bulk_mode_count",
            "bulk_localization_mean", "bulk_localization_std",
            "bulk_top_5_mass_mean", "bulk_top_5_mass_std",
            "bulk_top_10_mass_mean", "bulk_top_10_mass_std",
            "u_length", "u_entropy", "u_discrete_entropy", "u_localization_ratio", "u_participation_ratio",
            "v_length", "v_entropy", "v_discrete_entropy", "v_localization_ratio", "v_participation_ratio",
            "u_l2_fourth_moment", "u_l2_sixth_moment", "u_effective_support", "u_gini_abs",
            "u_top1_mass", "u_top5_mass", "u_top10_mass", "u_squared_amp_entropy", "u_stable_rank_surrogate",
            "v_l2_fourth_moment", "v_l2_sixth_moment", "v_effective_support", "v_gini_abs",
            "v_top1_mass", "v_top5_mass", "v_top10_mass", "v_squared_amp_entropy", "v_stable_rank_surrogate",
            "trap_balance_ratio", "trap_detected", "trap_eval_minus_bulk",
            "trap_diffuseness_score", "trap_risk_score", "trap_assessment",
            "spectral_excess_abs", "spectral_excess_rel",
            "trap_ipr", "bulk_ipr_mean", "bulk_ipr_std",
            "ipr_lift", "ipr_lift_excess_pos",
            "top_5_lift", "top_5_lift_excess_pos", "log1p_top_5_lift",
            "ov_lam_weighted_mean", "ov_lam_weighted_var",
            "ov_rank_mean", "ov_rank_std",
            "ov_hhi", "ov_participation", "ov_entropy", "ov_max",
            "trap_variance_burden_ipr", "trap_variance_burden_top5", "trap_variance_burden",
            "top_sector_l", "top_sector_l_effective",
            "trap_delta", "trap_q", "trap_diffuseness",
            "trap_q_uniform", "trap_diffuseness_uniform",
            "trap_top_sector_overlap", "trap_variance_burden_old",
            "layer_trap_variance_burden",
            "permute_fingerprint",
        ]


    def apply_analyze_traps(self, ww_layer, params=None):
        import hashlib
        if params is None: params = DEFAULT_PARAMS.copy()
        if len(ww_layer.Wmats) != 1:
            return ([], {}) if params.get("return_artifacts") else []

        original_basis_cache = None
        if params.get("compute_original_basis", True):
            original_basis_cache = self.compute_original_basis_for_traps(ww_layer, params=params)

        if params.get("already_randomized", False):
            p_ids = params.get("permuted_ids", None)
            if p_ids is None:
                raise ValueError(
                    f"Missing permute_ids for already-randomized layer_id={ww_layer.layer_id}. "
                    "Use layers=sorted(trap_state['permuted_ids'].keys()) and pass trap_state from randomize_model."
                )
            ww_layer.permute_ids = [np.asarray(p_ids, dtype=int)]
        elif params.get("permuted_ids") is not None:
            ww_layer.permute_ids = [np.asarray(params.get("permuted_ids"), dtype=int)]
            ww_layer.Wmats = [ww_layer.Wmats[0].reshape(-1)[ww_layer.permute_ids[0]].reshape(ww_layer.Wmats[0].shape)]
        else:
            self.apply_permute_W(ww_layer, params)
        self.apply_trap_mp_fit(ww_layer, params=params)
        if params.get("already_randomized", False) and len(getattr(ww_layer, "permute_ids", [])) == 0:
            raise ValueError(
                f"Missing permute_ids for already-randomized layer_id={ww_layer.layer_id}. "
                "Pass trap_state/permuted_ids and restrict analyze_traps() layers to randomized layers."
            )
        trace_event("analyze_traps_layer_start", phase="analyze_traps", layer_id=int(ww_layer.layer_id), layer_name=ww_layer.name, trap_burden_mode=params.get("trap_burden_mode"), bulk_mode_sample=params.get("bulk_mode_sample"), cached=bool(params.get("already_randomized", False)))
        W_perm = ww_layer.Wmats[0].astype(float)
        U_perm, S_perm, Vh_perm = svd_full(W_perm, method=params[SVD_METHOD])
        trap_mode_indices = self.identify_trap_mode_indices(ww_layer, params=params, svals=S_perm, evals_desc=S_perm*S_perm)
        bulk_stats = self.compute_bulk_trap_reference_metrics(ww_layer, trap_mode_indices, params=params) if params.get("compute_full_bulk_reference", True) else self.compute_fast_bulk_trap_reference_metrics(ww_layer, U_perm, S_perm, Vh_perm, trap_mode_indices, params=params)
        trap_rows=[]; artifacts=[]
        pids = np.asarray(ww_layer.permute_ids[0]) if len(getattr(ww_layer,'permute_ids',[]))>0 else None
        fp = hashlib.sha1(pids.tobytes()).hexdigest() if pids is not None else None
        for trap_index, mode_index in enumerate(trap_mode_indices, start=1):
            trap_row = self.analyze_single_trap(ww_layer, trap_mode_index=mode_index, original_basis_cache=original_basis_cache, params=params, trap_index=trap_index, bulk_stats=bulk_stats, precomputed_svd=(U_perm,S_perm,Vh_perm))
            trap_row.update(bulk_stats); trap_row['permute_fingerprint']=fp
            trap_rows.append(trap_row)
            artifacts.append({"layer_id": int(ww_layer.layer_id), "trap_index": int(trap_index), "trap_mode_index": int(mode_index), "sigma_perm": float(S_perm[mode_index]), "permute_fingerprint": fp, "T_perm": trap_row.get("T_perm"), "T_orig_raw": trap_row.get("T_orig"), "u_trap_perm": U_perm[:, mode_index], "v_trap_perm": Vh_perm[mode_index, :]})
        if trap_rows:
            layer_trap_variance_burden = float(np.nansum([row.get("trap_variance_burden_old", np.nan) for row in trap_rows]))
            for row in trap_rows: row["layer_trap_variance_burden"] = layer_trap_variance_burden

        layer_state={"layer_id": int(ww_layer.layer_id), "name": ww_layer.name, "longname": ww_layer.longname, "permuted_ids": pids, "permute_fingerprint": fp, "W_perm_shape": tuple(W_perm.shape), "U_perm": U_perm, "S_perm": S_perm, "Vh_perm": Vh_perm, "trap_mode_indices": [int(i) for i in trap_mode_indices], "artifacts": artifacts, "trap_rows": trap_rows, "bulk_stats": bulk_stats, "already_randomized": bool(params.get('already_randomized',False))}
        trace_event("trap_artifacts_cached", phase="analyze_traps", layer_id=int(ww_layer.layer_id), trap_count=len(artifacts), cached=True)
        trace_event("analyze_traps_layer_end", phase="analyze_traps", layer_id=int(ww_layer.layer_id), trap_count=len(trap_rows))
        if not params.get("already_randomized", False): self.apply_unpermute_W(ww_layer, params)
        return (trap_rows, layer_state) if params.get("return_artifacts") else trap_rows

    def compute_trap_delta(self, eval_perm, mp_bulk_max):
        if not (np.isfinite(eval_perm) and np.isfinite(mp_bulk_max)) or mp_bulk_max <= 0:
            return np.nan
        return float(max(eval_perm - mp_bulk_max, 0.0) / mp_bulk_max)

    def compute_trap_ipr_q(self, v):
        try:
            v = np.asarray(v, dtype=float).ravel()
            m = len(v)
            if m == 0:
                return np.nan, np.nan
            norm = float(np.linalg.norm(v))
            if not np.isfinite(norm) or norm <= 0:
                return np.nan, np.nan
            vu = v / norm
            trap_ipr = float(np.sum(vu ** 4))
            ipr_pt = 3.0 / (m + 2.0)
            trap_q = (trap_ipr - ipr_pt) / (1.0 - ipr_pt)
            trap_q = float(np.clip(max(trap_q, 0.0), 0.0, 1.0))
            return trap_ipr, trap_q
        except Exception:
            return np.nan, np.nan

    def compute_trap_ipr_q_uniform(self, v):
        try:
            v = np.asarray(v, dtype=float).ravel()
            m = len(v)
            if m == 0:
                return np.nan, np.nan
            norm = float(np.linalg.norm(v))
            if not np.isfinite(norm) or norm <= 0:
                return np.nan, np.nan
            vu = v / norm
            trap_ipr = float(np.sum(vu ** 4))
            ipr_uniform = 1.0 / m
            trap_q = (trap_ipr - ipr_uniform) / (1.0 - ipr_uniform)
            trap_q = float(np.clip(max(trap_q, 0.0), 0.0, 1.0))
            return trap_ipr, trap_q
        except Exception:
            return np.nan, np.nan

    def compute_top_sector_overlap(self, overlaps, top_sector_l):
        ov = np.asarray(overlaps, dtype=float).ravel()
        if ov.size == 0:
            return np.nan, 0
        s = float(np.sum(ov))
        if s > 0 and np.isfinite(s):
            ov = ov / s
        top_sector_l_effective = int(min(max(int(top_sector_l), 1), len(ov)))
        return float(np.sum(ov[:top_sector_l_effective])), top_sector_l_effective

    def compute_trap_variance_burden(self, trap_delta, trap_q, trap_top_sector_overlap):
        vals = [trap_delta, trap_q, trap_top_sector_overlap]
        if not np.all(np.isfinite(vals)):
            return np.nan
        return float((trap_delta ** 2) * trap_q * (trap_top_sector_overlap ** 2))


    def apply_trap_mp_fit(self, ww_layer, params=None):
        if params is None: params = DEFAULT_PARAMS.copy()
        self.apply_esd(ww_layer, params)
        self.apply_mp_fit(ww_layer, random=False, params=params)
        return ww_layer


    def identify_trap_mode_indices(self, ww_layer, params=None, svals=None, evals_desc=None):
        if params is None: params = DEFAULT_PARAMS.copy()
        # Keep trap-mode detection exactly aligned with remove_traps() artifact
        # collection so analyze_traps() and remove_traps() report the same trap
        # counts/indices for a given layer and seed.
        return remove_traps_ops.identify_trap_mode_indices(self, ww_layer, svals=svals, evals_desc=evals_desc)

    def _top_percent_abs_mass(self, mat, percent):
        flat = np.abs(np.asarray(mat, dtype=float)).ravel()
        if flat.size == 0:
            return 0.0
        total = float(np.sum(flat))
        if total <= 0.0:
            return 0.0
        k = int(np.ceil((float(percent) / 100.0) * flat.size))
        k = max(1, min(k, flat.size))
        top_sum = float(np.sum(np.partition(flat, -k)[-k:]))
        return top_sum / total

    def compute_bulk_trap_reference_metrics(self, ww_layer, trap_mode_indices, params=None):
        if params is None: params = DEFAULT_PARAMS.copy()
        if len(ww_layer.Wmats) != 1 or len(ww_layer.permute_ids) == 0:
            return {
                "bulk_mode_count": 0,
                "bulk_localization_mean": np.nan,
                "bulk_localization_std": np.nan,
                "bulk_top_5_mass_mean": np.nan,
                "bulk_top_5_mass_std": np.nan,
                "bulk_top_10_mass_mean": np.nan,
                "bulk_top_10_mass_std": np.nan,
                "bulk_ipr_mean": np.nan,
                "bulk_ipr_std": np.nan,
            }

        trace_event("analyze_traps_layer_start", phase="analyze_traps", layer_id=int(ww_layer.layer_id), layer_name=ww_layer.name, trap_burden_mode=params.get("trap_burden_mode"), bulk_mode_sample=params.get("bulk_mode_sample"), cached=bool(params.get("already_randomized", False)))
        trace_event("full_bulk_metrics", phase="analyze_traps", layer_id=int(ww_layer.layer_id), mode="full")
        W_perm = ww_layer.Wmats[0].astype(float)
        p_ids = ww_layer.permute_ids[0]
        U_perm, S_perm, Vh_perm = svd_full(W_perm, method=params[SVD_METHOD])
        trap_set = set(int(i) for i in trap_mode_indices)
        bulk_indices = [i for i in range(len(S_perm)) if i not in trap_set]

        if len(bulk_indices) == 0:
            return {
                "bulk_mode_count": 0,
                "bulk_localization_mean": np.nan,
                "bulk_localization_std": np.nan,
                "bulk_top_5_mass_mean": np.nan,
                "bulk_top_5_mass_std": np.nan,
                "bulk_top_10_mass_mean": np.nan,
                "bulk_top_10_mass_std": np.nan,
                "bulk_ipr_mean": np.nan,
                "bulk_ipr_std": np.nan,
            }

        bulk_localization = []
        bulk_top_5_mass = []
        bulk_top_10_mass = []
        bulk_ipr = []

        for mode_idx in bulk_indices:
            u_mode = U_perm[:, mode_idx]
            v_mode = Vh_perm[mode_idx, :]
            u_metrics = self._trap_vector_metrics(u_mode)
            v_metrics = self._trap_vector_metrics(v_mode)
            loc = 0.5 * (
                float(u_metrics.get("localization_ratio", np.nan)) +
                float(v_metrics.get("localization_ratio", np.nan))
            )

            T_perm = float(S_perm[mode_idx]) * np.outer(u_mode, v_mode)
            T_orig = unpermute_matrix(T_perm, p_ids)
            Ut, _, Vht = svd_full(T_orig, method=params[SVD_METHOD])
            u_trap = Ut[:, 0]
            v_trap = Vht.T[:, 0]
            bulk_localization.append(loc)
            bulk_top_5_mass.append(self._top_percent_abs_mass(T_orig, 5.0))
            bulk_top_10_mass.append(self._top_percent_abs_mass(T_orig, 10.0))
            bulk_ipr.append(0.5 * (float(np.sum(u_trap ** 4)) + float(np.sum(v_trap ** 4))))

        return {
            "bulk_mode_count": int(len(bulk_indices)),
            "bulk_localization_mean": float(np.nanmean(bulk_localization)),
            "bulk_localization_std": float(np.nanstd(bulk_localization)),
            "bulk_top_5_mass_mean": float(np.nanmean(bulk_top_5_mass)),
            "bulk_top_5_mass_std": float(np.nanstd(bulk_top_5_mass)),
            "bulk_top_10_mass_mean": float(np.nanmean(bulk_top_10_mass)),
            "bulk_top_10_mass_std": float(np.nanstd(bulk_top_10_mass)),
            "bulk_ipr_mean": float(np.nanmean(bulk_ipr)),
            "bulk_ipr_std": float(np.nanstd(bulk_ipr)),
        }



    def compute_fast_bulk_trap_reference_metrics(self, ww_layer, U_perm, S_perm, Vh_perm, trap_mode_indices, params=None):
        if params is None: params = DEFAULT_PARAMS.copy()
        trap_set = set(int(i) for i in trap_mode_indices)
        bulk_indices = [i for i in range(len(S_perm)) if i not in trap_set]
        bulk_mode_count = int(len(bulk_indices))
        sample = params.get("bulk_mode_sample", 10)
        if sample is not None and len(bulk_indices) > int(sample):
            seed = int(params.get("seed", 0))
            rng = np.random.RandomState(seed)
            bulk_indices = sorted(rng.choice(bulk_indices, size=int(sample), replace=False).tolist())

        if len(bulk_indices) == 0:
            trace_event("fast_bulk_metrics", phase="analyze_traps", layer_id=int(ww_layer.layer_id), mode="fast", available_bulk_modes=bulk_mode_count, sampled_bulk_modes=0, bulk_mode_sample=sample)
            return {"bulk_mode_count": bulk_mode_count, "bulk_mode_sample_used": 0, "available_bulk_modes": bulk_mode_count, "sampled_bulk_modes": 0, "bulk_mode_sample": sample, "bulk_localization_mean": np.nan, "bulk_localization_std": np.nan, "bulk_top_5_mass_mean": np.nan, "bulk_top_5_mass_std": np.nan, "bulk_top_10_mass_mean": np.nan, "bulk_top_10_mass_std": np.nan, "bulk_ipr_mean": np.nan, "bulk_ipr_std": np.nan}
        loc=[]; top5=[]; top10=[]; ipr=[]
        for mode_idx in bulk_indices:
            u_mode = U_perm[:, mode_idx]; v_mode = Vh_perm[mode_idx, :]
            um=self._trap_vector_metrics(u_mode); vm=self._trap_vector_metrics(v_mode)
            loc.append(0.5*(float(um.get("localization_ratio", np.nan))+float(vm.get("localization_ratio", np.nan))))
            ua=np.abs(u_mode); va=np.abs(v_mode)
            top5.append(0.5*(float(np.sum(np.partition(ua,-max(1,int(np.ceil(0.05*ua.size))))[-max(1,int(np.ceil(0.05*ua.size))):]))/(np.sum(ua)+1e-12)+float(np.sum(np.partition(va,-max(1,int(np.ceil(0.05*va.size))))[-max(1,int(np.ceil(0.05*va.size))):]))/(np.sum(va)+1e-12)))
            top10.append(0.5*(float(np.sum(np.partition(ua,-max(1,int(np.ceil(0.1*ua.size))))[-max(1,int(np.ceil(0.1*ua.size))):]))/(np.sum(ua)+1e-12)+float(np.sum(np.partition(va,-max(1,int(np.ceil(0.1*va.size))))[-max(1,int(np.ceil(0.1*va.size))):]))/(np.sum(va)+1e-12)))
            ipr.append(0.5*(float(np.sum(u_mode**4))+float(np.sum(v_mode**4))))
        sampled = int(len(bulk_indices))
        trace_event("fast_bulk_metrics", phase="analyze_traps", layer_id=int(ww_layer.layer_id), mode="fast", available_bulk_modes=bulk_mode_count, sampled_bulk_modes=sampled, bulk_mode_sample=sample)
        return {"bulk_mode_count": bulk_mode_count, "bulk_mode_sample_used": sampled, "available_bulk_modes": bulk_mode_count, "sampled_bulk_modes": sampled, "bulk_mode_sample": sample, "bulk_localization_mean": float(np.nanmean(loc)), "bulk_localization_std": float(np.nanstd(loc)), "bulk_top_5_mass_mean": float(np.nanmean(top5)), "bulk_top_5_mass_std": float(np.nanstd(top5)), "bulk_top_10_mass_mean": float(np.nanmean(top10)), "bulk_top_10_mass_std": float(np.nanstd(top10)), "bulk_ipr_mean": float(np.nanmean(ipr)), "bulk_ipr_std": float(np.nanstd(ipr))}

    def compute_original_basis_for_traps(self, ww_layer, params=None):
        if params is None: params = DEFAULT_PARAMS.copy()
        if len(ww_layer.Wmats) != 1:
            return None

        trace_event("original_basis_metrics", phase="analyze_traps", layer_id=int(ww_layer.layer_id))
        W_true = ww_layer.Wmats[0].astype(float)
        if params.get("already_randomized"):
            p_ids = params.get("permuted_ids")
            if p_ids is None:
                raise ValueError(f"Missing permute_ids for already-randomized layer_id={ww_layer.layer_id}.")
            W_true = unpermute_matrix(W_true, p_ids)
        U0, S0, V0h = svd_full(W_true, method=params[SVD_METHOD])
        return {
            "W_true": W_true,
            "U0": U0,
            "S0": S0,
            "V0": V0h.T,
        }


    def analyze_single_trap(self, ww_layer, trap_mode_index, original_basis_cache=None, params=None, trap_index=1, bulk_stats=None, precomputed_svd=None):
        if params is None: params = DEFAULT_PARAMS.copy()
        if original_basis_cache is None and params.get("compute_original_basis", True):
            original_basis_cache = self.compute_original_basis_for_traps(ww_layer, params=params)
        if bulk_stats is None:
            bulk_stats = {}

        W_perm = ww_layer.Wmats[0].astype(float)
        p_ids = ww_layer.permute_ids[0]

        if precomputed_svd is not None:
            U_perm, S_perm, Vh_perm = precomputed_svd
        else:
            U_perm, S_perm, Vh_perm = svd_full(W_perm, method=params[SVD_METHOD])
        V_perm = Vh_perm.T

        sigma_perm = float(S_perm[trap_mode_index])
        u_perm = U_perm[:, trap_mode_index]
        v_perm = V_perm[:, trap_mode_index]

        T_perm = sigma_perm * np.outer(u_perm, v_perm)
        T_orig = unpermute_matrix(T_perm, p_ids)

        top_5_mass = self._top_percent_abs_mass(T_orig, 5.0)
        top_10_mass = self._top_percent_abs_mass(T_orig, 10.0)

        if params.get("compute_original_trap_svd", True):
            trace_event("original_trap_svd", phase="analyze_traps", layer_id=int(ww_layer.layer_id))
            Ut, St, Vht = svd_full(T_orig, method=params[SVD_METHOD])
            u_trap = Ut[:, 0]
            v_trap = Vht.T[:, 0]
        else:
            St = np.array([sigma_perm], dtype=float)
            u_trap = u_perm
            v_trap = v_perm

        if original_basis_cache is None:
            U0 = U_perm
            V0 = V_perm
        else:
            U0 = original_basis_cache["U0"]
            V0 = original_basis_cache["V0"]

        left_overlaps = np.abs(U0.T @ u_trap) ** 2
        right_overlaps = np.abs(V0.T @ v_trap) ** 2

        left_top_mode = int(np.argmax(left_overlaps))
        right_top_mode = int(np.argmax(right_overlaps))
        left_top_mass = float(np.max(left_overlaps))
        right_top_mass = float(np.max(right_overlaps))

        eps = 1e-12
        left_overlap_entropy = float(-np.sum((left_overlaps + eps) * np.log(left_overlaps + eps)))
        right_overlap_entropy = float(-np.sum((right_overlaps + eps) * np.log(right_overlaps + eps)))
        left_overlap_ipr = float(np.sum(left_overlaps ** 2))
        right_overlap_ipr = float(np.sum(right_overlaps ** 2))

        st_sq = St * St
        rank1_mass_after_unpermute = float(st_sq[0] / (np.sum(st_sq) + eps))

        u_metrics = self._trap_vector_metrics(u_trap)
        v_metrics = self._trap_vector_metrics(v_trap)
        u_oi = self._trap_vector_order_invariant_stats(u_trap)
        v_oi = self._trap_vector_order_invariant_stats(v_trap)

        eval_perm = sigma_perm ** 2
        left_ipr, left_q = self.compute_trap_ipr_q(u_trap)
        right_ipr, right_q = self.compute_trap_ipr_q(v_trap)
        _, left_q_uniform = self.compute_trap_ipr_q_uniform(u_trap)
        _, right_q_uniform = self.compute_trap_ipr_q_uniform(v_trap)
        trap_ipr = float(np.nanmean([left_ipr, right_ipr])) if np.any(np.isfinite([left_ipr, right_ipr])) else np.nan
        finite_q = [q for q in [left_q, right_q] if np.isfinite(q)]
        if len(finite_q) == 2:
            trap_q = float(np.sqrt(finite_q[0] * finite_q[1]))
        else:
            trap_q = finite_q[0] if finite_q else np.nan
        finite_qu = [q for q in [left_q_uniform, right_q_uniform] if np.isfinite(q)]
        if len(finite_qu) == 2:
            trap_q_uniform = float(np.sqrt(finite_qu[0] * finite_qu[1]))
        else:
            trap_q_uniform = finite_qu[0] if finite_qu else np.nan
        trap_diffuseness = float(1.0 - trap_q) if np.isfinite(trap_q) else np.nan
        trap_diffuseness_uniform = float(1.0 - trap_q_uniform) if np.isfinite(trap_q_uniform) else np.nan
        top_sector_l = int(params.get("top_sector_l", 1))
        trap_top_sector_overlap, top_sector_l_effective = self.compute_top_sector_overlap(right_overlaps, top_sector_l)
        trap_delta = self.compute_trap_delta(eval_perm, float(ww_layer.bulk_max))
        trap_variance_burden_old = self.compute_trap_variance_burden(trap_delta, trap_q, trap_top_sector_overlap)
        trap_result = {
            "layer_id": ww_layer.layer_id,
            "name": ww_layer.name,
            "longname": ww_layer.longname,
            "layer_type": str(ww_layer.the_type),
            "N": ww_layer.N,
            "M": ww_layer.M,
            "rf": ww_layer.rf,
            "Q": ww_layer.N / ww_layer.M if ww_layer.M > 0 else np.nan,
            "trap_index": int(trap_index),
            "perm_mode_index": int(trap_mode_index),
            "trap_mode_index": int(trap_mode_index),
            "sigma_perm": sigma_perm,
            "eval_perm": float(eval_perm),
            "mp_bulk_max": float(ww_layer.bulk_max),
            "mp_bulk_min": float(ww_layer.bulk_min),
            "sigma_mp": float(ww_layer.sigma_mp),
            "num_spikes": int(ww_layer.num_spikes),
            "rank1_mass_after_unpermute": rank1_mass_after_unpermute,
            "sigma_trap_top": float(St[0]),
            "left_top_mode": left_top_mode,
            "right_top_mode": right_top_mode,
            "left_top_mass": left_top_mass,
            "right_top_mass": right_top_mass,
            "left_overlap_entropy": left_overlap_entropy,
            "right_overlap_entropy": right_overlap_entropy,
            "left_overlap_ipr": left_overlap_ipr,
            "right_overlap_ipr": right_overlap_ipr,
            "top_5_mass": float(top_5_mass),
            "top_10_mass": float(top_10_mass),
            "top_sector_l": top_sector_l,
            "top_sector_l_effective": int(top_sector_l_effective),
            "trap_delta": trap_delta,
            "trap_ipr": trap_ipr,
            "trap_q": trap_q,
            "trap_diffuseness": trap_diffuseness,
            "trap_q_uniform": trap_q_uniform,
            "trap_diffuseness_uniform": trap_diffuseness_uniform,
            "trap_top_sector_overlap": trap_top_sector_overlap,
            "trap_variance_burden_old": trap_variance_burden_old,
            "trap_detected": True,
            "trap_eval_minus_bulk": float(eval_perm - ww_layer.bulk_max),
        }
        if params.get("trap_burden", False):
            variant = params.get("trap_burden_variant", "top5")
            if variant not in {"ipr", "top5", "both", "top10", "mean"}:
                raise ValueError("trap_burden_variant must be one of {'ipr','top5','both','top10','mean'}")

            mp_bulk_max = trap_result.get("mp_bulk_max", np.nan)
            spectral_excess_abs = float(max(eval_perm - mp_bulk_max, 0.0)) if np.isfinite(mp_bulk_max) else np.nan
            spectral_excess_rel = np.nan
            if np.isfinite(mp_bulk_max) and mp_bulk_max != 0.0:
                spectral_excess_rel = float(spectral_excess_abs / mp_bulk_max)

            bulk_ipr_mean = bulk_stats.get("bulk_ipr_mean", np.nan)
            ipr_lift = np.nan
            ipr_lift_excess_pos = np.nan
            if np.isfinite(bulk_ipr_mean) and bulk_ipr_mean != 0.0:
                ipr_lift = float(trap_ipr / bulk_ipr_mean)
                ipr_lift_excess_pos = float(max(ipr_lift - 1.0, 0.0))

            bulk_top_5_mass_mean = bulk_stats.get("bulk_top_5_mass_mean", np.nan)
            top_5_lift = np.nan
            top_5_lift_excess_pos = np.nan
            log1p_top_5_lift = np.nan
            if np.isfinite(bulk_top_5_mass_mean) and bulk_top_5_mass_mean != 0.0:
                top_5_lift = float(top_5_mass / bulk_top_5_mass_mean)
                top_5_lift_excess_pos = float(max(top_5_lift - 1.0, 0.0))
                log1p_top_5_lift = float(np.log1p(top_5_lift))

            # Reuse the same right singular basis for all overlap statistics.
            # For wide layers its extra null modes have zero eigenvalues.
            svals = S_perm if original_basis_cache is None else original_basis_cache["S0"]
            lam = np.zeros_like(right_overlaps)
            lam[:len(svals)] = svals ** 2
            p_sum = float(np.sum(right_overlaps))
            if p_sum > 0:
                p = right_overlaps / p_sum
                ov_lam_weighted_mean = float(np.sum(p * lam))
                ov_lam_weighted_var = float(np.sum(p * (lam - ov_lam_weighted_mean) ** 2))
                ranks = np.arange(1, len(lam) + 1, dtype=float)
                ov_rank_mean = float(np.sum(p * ranks))
                ov_rank_std = float(np.sqrt(np.sum(p * (ranks - ov_rank_mean) ** 2)))
                ov_hhi = float(np.sum(p ** 2))
                ov_participation = float(1.0 / ov_hhi) if ov_hhi > 0 else np.nan
                p_safe = p[p > 0]
                ov_entropy = float(-np.sum(p_safe * np.log(p_safe))) if p_safe.size else np.nan
                ov_max = float(np.max(p)) if p.size else np.nan
            else:
                ov_lam_weighted_mean = np.nan
                ov_lam_weighted_var = np.nan
                ov_rank_mean = np.nan
                ov_rank_std = np.nan
                ov_hhi = np.nan
                ov_participation = np.nan
                ov_entropy = np.nan
                ov_max = np.nan

            trap_variance_burden_ipr = float(spectral_excess_abs * ipr_lift_excess_pos * ov_lam_weighted_var) if np.all(
                np.isfinite([spectral_excess_abs, ipr_lift_excess_pos, ov_lam_weighted_var])
            ) else np.nan
            trap_variance_burden_top5 = float(spectral_excess_abs * log1p_top_5_lift * ov_rank_mean) if np.all(
                np.isfinite([spectral_excess_abs, log1p_top_5_lift, ov_rank_mean])
            ) else np.nan
            top_10_lift = np.nan
            bulk_top_10 = bulk_stats.get("bulk_top_10_mass_mean", np.nan)
            if np.isfinite(bulk_top_10) and bulk_top_10 != 0.0:
                top_10_lift = float(top_10_mass / bulk_top_10)
            trap_variance_burden_top10 = float(spectral_excess_abs * np.log1p(top_10_lift) * ov_rank_mean) if np.all(
                np.isfinite([spectral_excess_abs, top_10_lift, ov_rank_mean])
            ) else np.nan
            if variant in {"top5", "both"}:
                trap_variance_burden = trap_variance_burden_top5
            elif variant == "top10":
                trap_variance_burden = trap_variance_burden_top10
            elif variant == "mean":
                vals = [v for v in [trap_variance_burden_ipr, trap_variance_burden_top5] if np.isfinite(v)]
                trap_variance_burden = float(np.mean(vals)) if vals else np.nan
            else:
                trap_variance_burden = trap_variance_burden_ipr

            trap_result.update({
                "spectral_excess_abs": spectral_excess_abs,
                "spectral_excess_rel": spectral_excess_rel,
                "trap_ipr": float(trap_ipr),
                "ipr_lift": ipr_lift,
                "ipr_lift_excess_pos": ipr_lift_excess_pos,
                "top_5_lift": top_5_lift,
                "top_5_lift_excess_pos": top_5_lift_excess_pos,
                "log1p_top_5_lift": log1p_top_5_lift,
                "ov_lam_weighted_mean": ov_lam_weighted_mean,
                "ov_lam_weighted_var": ov_lam_weighted_var,
                "ov_rank_mean": ov_rank_mean,
                "ov_rank_std": ov_rank_std,
                "ov_hhi": ov_hhi,
                "ov_participation": ov_participation,
                "ov_entropy": ov_entropy,
                "ov_max": ov_max,
                "trap_variance_burden_ipr": trap_variance_burden_ipr,
                "trap_variance_burden_top5": trap_variance_burden_top5,
                "trap_variance_burden": trap_variance_burden,
            })

        for k, v in u_metrics.items():
            trap_result[f"u_{k}"] = v
        for k, v in v_metrics.items():
            trap_result[f"v_{k}"] = v
        for k, v in u_oi.items():
            trap_result[f"u_{k}"] = v
        for k, v in v_oi.items():
            trap_result[f"v_{k}"] = v

        trap_result["trap_balance_ratio"] = float(
            trap_result["u_effective_support"] / (trap_result["v_effective_support"] + 1e-12)
        )
        trap_result.update(self.assess_trap_diffuseness(trap_result))

        trap_result["left_overlaps"] = left_overlaps
        trap_result["right_overlaps"] = right_overlaps
        trap_result["u_trap"] = u_trap
        trap_result["v_trap"] = v_trap
        trap_result["T_orig"] = T_orig
        trap_result["perm_evals_sorted"] = np.array(ww_layer.evals).copy()
        if len(ww_layer.permute_ids) > 0:
            trap_result["permute_fingerprint"] = hashlib.sha1(np.asarray(ww_layer.permute_ids[0]).tobytes()).hexdigest()
        else:
            trap_result["permute_fingerprint"] = None

        if params[PLOT]:
            self.plot_trap_analysis(ww_layer, trap_result, params=params)

        trap_result.pop("left_overlaps", None)
        trap_result.pop("right_overlaps", None)
        trap_result.pop("u_trap", None)
        trap_result.pop("v_trap", None)
        if not params.get("_keep_trap_matrix", False):
            trap_result.pop("T_orig", None)
        trap_result.pop("perm_evals_sorted", None)

        return trap_result


    def assess_trap_diffuseness(self, trap_result):
        """Heuristic classifier for trap severity in original weight space.

        Trap risk is computed from normalized trap strength and then explicitly
        downweighted by diffuseness. This is intentionally a separate function so it
        can be unit-tested and adjusted independently.
        """
        eps = 1e-12

        u_len = max(float(trap_result.get("u_length", 0.0)), 1.0)
        v_len = max(float(trap_result.get("v_length", 0.0)), 1.0)

        u_eff = float(trap_result.get("u_effective_support", 0.0)) / u_len
        v_eff = float(trap_result.get("v_effective_support", 0.0)) / v_len

        u_ent = float(trap_result.get("u_squared_amp_entropy", 0.0)) / np.log(u_len + eps)
        v_ent = float(trap_result.get("v_squared_amp_entropy", 0.0)) / np.log(v_len + eps)

        top1_local = 0.5 * (float(trap_result.get("u_top1_mass", 1.0)) + float(trap_result.get("v_top1_mass", 1.0)))
        gini_local = 0.5 * (float(trap_result.get("u_gini_abs", 1.0)) + float(trap_result.get("v_gini_abs", 1.0)))
        overlap_local = 0.5 * (float(trap_result.get("left_top_mass", 1.0)) + float(trap_result.get("right_top_mass", 1.0)))

        diffuseness_score = float(np.clip(
            0.30 * u_eff +
            0.30 * v_eff +
            0.20 * u_ent +
            0.20 * v_ent -
            0.30 * top1_local -
            0.20 * gini_local -
            0.20 * overlap_local,
            0.0, 1.0
        ))

        trap_strength = float(trap_result.get("trap_eval_minus_bulk", 0.0))
        bulk = abs(float(trap_result.get("mp_bulk_max", 0.0))) + eps
        base_strength = max(trap_strength, 0.0) / bulk
        diffuseness_score = float(np.clip(diffuseness_score, 0.0, 1.0))
        risk_score = float(np.clip(base_strength * (1.0 - diffuseness_score), 0.0, 1.0))

        if risk_score >= 0.50:
            assessment = "localized_risky"
        elif diffuseness_score >= 0.55:
            assessment = "benign_diffuse"
        else:
            assessment = "mixed"

        return {
            "trap_diffuseness_score": diffuseness_score,
            "trap_risk_score": risk_score,
            "trap_assessment": assessment,
        }


    def plot_trap_analysis(self, ww_layer, trap_result, params=None):
        if params is None: params = DEFAULT_PARAMS.copy()

        savefig = params[SAVEFIG]
        savedir = params[SAVEDIR]

        trap_idx = trap_result["trap_index"]
        mode_idx = trap_result["perm_mode_index"]
        plot_id = f"{ww_layer.plot_id}.trap{trap_idx}"

        evals = trap_result["perm_evals_sorted"]
        x = np.arange(len(evals))
        plt.plot(x, evals, marker='.', linestyle='None', alpha=0.7)
        plt.axhline(trap_result["mp_bulk_max"], color='red', linestyle='--', label='bulk_max')
        plt.axhline(trap_result["mp_bulk_min"], color='orange', linestyle=':', label='bulk_min')
        plt.title(f"Permuted spectrum L{ww_layer.layer_id} {ww_layer.name} trap {mode_idx}")
        plt.legend()
        if savefig:
            save_fig(plt, "trap.mpfit", plot_id, savedir)
        plt.show(); plt.clf()

        T_orig = trap_result["T_orig"]
        vmax = np.quantile(np.abs(T_orig), 0.995)
        plt.imshow(T_orig, cmap='coolwarm', vmin=-vmax, vmax=vmax, aspect='auto')
        plt.colorbar()
        plt.title(f"Unpermuted trap matrix L{ww_layer.layer_id} {ww_layer.name} trap {mode_idx}")
        if savefig:
            save_fig(plt, "trap.heatmap", plot_id, savedir)
        plt.show(); plt.clf()

        left_overlaps = trap_result["left_overlaps"]
        right_overlaps = trap_result["right_overlaps"]

        plt.plot(np.arange(len(left_overlaps)), left_overlaps, marker='.')
        plt.title(f"Left overlaps L{ww_layer.layer_id} trap {mode_idx}")
        if savefig:
            save_fig(plt, "trap.left_overlap", plot_id, savedir)
        plt.show(); plt.clf()

        plt.plot(np.arange(len(right_overlaps)), right_overlaps, marker='.')
        plt.title(f"Right overlaps L{ww_layer.layer_id} trap {mode_idx}")
        if savefig:
            save_fig(plt, "trap.right_overlap", plot_id, savedir)
        plt.show(); plt.clf()

        u_trap = trap_result["u_trap"]
        v_trap = trap_result["v_trap"]

        plt.plot(np.arange(len(u_trap)), u_trap)
        plt.title(f"Left trap vector L{ww_layer.layer_id} trap {mode_idx}")
        if savefig:
            save_fig(plt, "trap.left_vec", plot_id, savedir)
        plt.show(); plt.clf()

        plt.hist(np.abs(u_trap), bins=50, alpha=0.8)
        plt.title(f"Left trap |coeff| histogram L{ww_layer.layer_id} trap {mode_idx}")
        plt.xlabel("|coefficient|")
        plt.ylabel("count")
        if savefig:
            save_fig(plt, "trap.left_vec_hist", plot_id, savedir)
        plt.show(); plt.clf()

        plt.plot(np.arange(len(v_trap)), v_trap)
        plt.title(f"Right trap vector L{ww_layer.layer_id} trap {mode_idx}")
        if savefig:
            save_fig(plt, "trap.right_vec", plot_id, savedir)
        plt.show(); plt.clf()

        plt.hist(np.abs(v_trap), bins=50, alpha=0.8)
        plt.title(f"Right trap |coeff| histogram L{ww_layer.layer_id} trap {mode_idx}")
        plt.xlabel("|coefficient|")
        plt.ylabel("count")
        if savefig:
            save_fig(plt, "trap.right_vec_hist", plot_id, savedir)
        plt.show(); plt.clf()


    def _trap_vector_metrics(self, vec):
        return {
            "length": float(len(vec)),
            "entropy": float(vector_entropy(vec)),
            "discrete_entropy": float(discrete_entropy(vec)),
            "localization_ratio": float(localization_ratio(vec)),
            "participation_ratio": float(participation_ratio(vec)),
        }


    def _gini_abs(self, vec):
        p = np.abs(np.asarray(vec).flatten())
        if len(p) == 0:
            return 0.0
        s = np.sum(p)
        if s <= 0:
            return 0.0
        p = np.sort(p)
        n = len(p)
        idx = np.arange(1, n + 1)
        return float((2 * np.sum(idx * p)) / (n * s) - (n + 1) / n)


    def _topk_mass_fractions(self, vec, ks=(1, 5, 10)):
        p = np.sort(np.abs(np.asarray(vec).flatten()))[::-1]
        s = np.sum(p)
        out = {}
        for k in ks:
            kk = min(k, len(p))
            if s <= 0 or kk == 0:
                out[f"top{k}_mass"] = 0.0
            else:
                out[f"top{k}_mass"] = float(np.sum(p[:kk]) / s)
        return out


    def _trap_vector_order_invariant_stats(self, vec):
        x = np.asarray(vec).flatten()
        abs_x = np.abs(x)
        l2 = np.linalg.norm(abs_x)
        if l2 <= 0:
            l2_norm = abs_x
        else:
            l2_norm = abs_x / l2

        l2_fourth = float(np.sum(l2_norm ** 4))
        l2_sixth = float(np.sum(l2_norm ** 6))

        sq = x * x
        sq_sum = np.sum(sq)
        if sq_sum <= 0:
            q = np.zeros_like(x)
        else:
            q = sq / sq_sum

        effective_support = float(1.0 / (np.sum(q ** 2) + 1e-12))
        squared_amp_entropy = float(-np.sum(q * np.log(q + 1e-12)))

        stable_rank_surrogate = float((np.sum(abs_x ** 2) ** 2) / (np.sum(abs_x ** 4) + 1e-12))

        out = {
            "l2_fourth_moment": l2_fourth,
            "l2_sixth_moment": l2_sixth,
            "effective_support": effective_support,
            "gini_abs": float(self._gini_abs(vec)),
            "squared_amp_entropy": squared_amp_entropy,
            "stable_rank_surrogate": stable_rank_surrogate,
        }
        out.update(self._topk_mass_fractions(vec, ks=(1, 5, 10)))
        return out
    
    def get_summary(self, details=None, include_synthetic=False, model_average="auto"):
        """Summarize existing fits without running analyze again.

        Block mode uses eligible Q, K, OV and joint MLP rows by default.
        model_average="legacy" restores ordinary-layer means. The historical
        include_synthetic=True switch retains the all-row diagnostic mean.
        """
        return summarize_details(self.details if details is None else details,
                                 model_average=model_average, include_synthetic=include_synthetic)

    def set_model_(self, model, base_model=None):
        """Set the model if it has not been set for this object
        
        maybe we should read the config file here ?  maybe user should specify the config file ?"""
        
        logger.info(f"SET MODEL: {model}, {base_model}")
        self.model = model or self.model
        if self.model is None:
            logger.fatal("unknown model, stopping")
                        
        if model is not None and self.base_model is None:
            self.base_model = base_model
            
        if self.framework is None:
            self.framework = self.infer_framework(self.model) 
            if not WeightWatcher.valid_framework(self.framework):
                logger.fatal(f"{self.framework} is not a valid framework, stopping")
      
        
        if self.base_model is not None:
            base_framework = self.infer_framework(self.base_model) 
            if not WeightWatcher.valid_framework(self.framework):
                logger.fatal(f"{base_framework} is not a valid base_framework, stopping")
                
            if base_framework!=self.framework:
                 logger.fatal(f"base_framework {base_framework} is different from model framework {self.framework}, stopping")
                 
        #issue #243
        if self.framework==FRAMEWORK.PYSTATEDICT:
            if 'state_dict' in self.model:
                self.model = self.model['state_dict']
                
            if self.base_model is not None:
                if 'state_dict' in self.base_model:
                    self.model = self.base_model['state_dict']
                 
        return 
    
    
                
    # test with https://github.com/osmr/imgclsmob/blob/master/README.md
    def describe(self, model=None, layers=[], min_evals=DEFAULT_MIN_EVALS, max_evals=DEFAULT_MAX_EVALS,
                min_size=None, max_size=None, max_N=DEFAULT_MAX_N,
                glorot_fix=False, 
                savefig=DEF_SAVE_DIR, ww2x=False, pool=True,
                conv2d_fft=False,  fft=False, conv2d_norm=True, 
                intra=False, channels=None, stacked=False,  start_ids=0,                 
                base_model=None, peft=DEFAULT_PEFT, include_moe_experts=False,
                attention_blocks=False, attention_spectrum="squared",
                num_heads=None, num_kv_heads=None, attention_rotation=None, mlp_blocks=None):
        """
        Like analyze(), without computing spectra or power-law fits.
        Use the same attention_blocks and mlp_blocks options as analyze().
        With attention_blocks=True, obtain the IDs for the same model and
        options here before selecting projection or per-head product rows.
        Match the size thresholds used for analysis when selecting rows.
        """

        self.set_model_(model, base_model)    
        
        if min_size or max_size:
            logger.warning("min_size and max_size options changed to min_evals, max_evals, ignored for now")     

        if ww2x:
            logger.warning("WW2X option deprecated, reverting too POOL=False")
            ww2x=False
            pool=False
            
        params = DEFAULT_PARAMS.copy()
        # describe() only reads layer metadata. The joint fitter's limits
        # on intra-layer spectra do not apply to this iterator.
        params[PL_PACKAGE] = WW_POWERLAW_PACKAGE
        if include_moe_experts:
            params["include_moe_experts"] = True
            params["describe_moe_metadata"] = not (intra or stacked or peft or self.base_model is not None)

        if (attention_blocks or mlp_blocks is not None or attention_spectrum != "squared"
                or num_heads is not None or num_kv_heads is not None or attention_rotation is not None):
            from .attention import configure
            configure(params, attention_blocks, attention_spectrum, num_heads, num_kv_heads,
                      attention_rotation, metadata=True, mlp_blocks=mlp_blocks)
        params[MIN_EVALS] = min_evals 
        params[MAX_EVALS] = max_evals
        params[MAX_N] = max_N
      
        # params[NORMALIZE] = normalize  #removed 0.6.5 
        params[GLOROT_FIT] = glorot_fix
        params[CONV2D_NORM] = conv2d_norm
        
        params[CONV2D_FFT] = conv2d_fft
        params[WW2X] = ww2x   
        params[POOL] = pool   

        params[FFT] = fft
        
        params[INTRA] = intra 
        params[CHANNELS_STR] = channels
        params[LAYERS] = layers
        params[STACKED] = stacked
        
        params[SAVEFIG] = savefig
        #params[SAVEDIR] = savedir
        params[START_IDS] = start_ids
        
        params[PEFT] = peft

        
        logger.info("params {}".format(params))
        if not WeightWatcher.valid_params(params):
            msg = "Error, params not valid: \n {}".format(params)
            logger.error(msg)
            raise Exception(msg)
        params = self.normalize_params(params)

        layer_iterator = self.make_layer_iterator(model=self.model, layers=layers, params=params, base_model=self.base_model)     
        details = pd.DataFrame(columns=[])
           
        for ww_layer in layer_iterator:
            if not ww_layer.skipped and ww_layer.has_weights:
                ww_layer.add_expected_num_evals(pool, conv2d_fft)
                data = pd.DataFrame.from_records(ww_layer.get_row() , index=[0])
                details = pd.concat([details,data], ignore_index=True)

        if len(details)>0:
        # Reorder the columns so that layer_id and name come first.
            lead_cols = ["layer_id", "name"]
            details = details[lead_cols + [c for c in details.columns if not c in lead_cols]]
        else:
            logger.warning("No layers found")
        return details

    @staticmethod
    def valid_params(params, *, raise_on_error=False):
        """Validate the input parameters, return True if valid, False otherwise"""
        
        valid = True        
        xmin = params.get('xmin')

        if xmin and xmin not in [XMIN.UNKNOWN, XMIN.AUTO, XMIN.PEAK]:
            logger.warning("param xmin unknown, ignoring {}".format(xmin))
            valid = False
            
        min_evals = params.get(MIN_EVALS) 
        max_evals = params.get(MAX_EVALS)
        max_N = params.get(MAX_N)
        
        if min_evals and max_evals and min_evals >= max_evals:
            logger.warning("min_evals {} > max_evals {}".format(min_evals, max_evals))
            valid = False
        elif max_evals and max_evals < -1:
            logger.warning(" max_evals {} < -1 ".format(max_evals))
            valid = False
        
        if  max_N < max_evals:
            logger.warning(f" max_N {max_N} < max_evals {max_evals}")
            valid = False
            
        if max_N < min_evals:
            logger.warning(f" max_N {max_N} < min_evals {max_evals}")
            valid = False

        svd_method = params.get(SVD_METHOD)
        if svd_method not in VALID_SVD_METHODS:
            logger.warning("unrecognized svd_method {}. Must be one of {}".format(svd_method, VALID_SVD_METHODS))
            valid = False
            
        
        if params.get(WW2X):
            logger.warning("ww2x option deprecated, please use pool=false")
            valid = False

            
        # can not specify ww2x and conv2d_fft at same time
        # NOT SURE ABOUT THIS
        if not params.get(POOL) and params.get('conv2d_fft'):
            logger.warning("can not specify conv2d_fft without pool=True")
            valid = False
            
            
        # can not specify intra and conv2d_fft at same time
        if params.get(INTRA) and params.get('conv2d_fft'):
            logger.warning("can not specify intra and conv2d_fft")
            valid = False
        
        # channels must be None, 'first', or 'last'
        channels = params.get(CHANNELS_STR) 
        if channels is not None and isinstance(channels,str):
            if channels.lower() != FIRST and channels.lower() != LAST:
                logger.warning("unknown channels {}".format(channels))
                valid = False

        # layer can be an  list of all + or all -  integers
        # eventually this to be exteneisvly united tested
        filters = params.get(LAYERS) 
        if filters is not None:
            if isinstance(filters, numbers.Integral):
                filters = [filters]
            elif isinstance(filters, np.ndarray):
                filters = filters.tolist()
          
            filter_ids = [int(f) for f in filters if isinstance(f, numbers.Integral)]

            if len(filter_ids) > 0:
                if np.max(filter_ids) > 0 and np.min(filter_ids) < 0:
                    logger.warning("layer filter ids must be all > 0 or < 0: {}".format(filter_ids))
                    valid = False
         
        savefig = params.get(SAVEFIG)
        savedir = params.get(SAVEDIR)
        if savefig and isinstance(savefig,bool):
            logger.info("Saving all images to {}".format(savedir))
        elif savefig and isinstance(savefig,str):
            # noteL this is a global change, not ideal but I think its ok
            params[SAVEDIR] = savefig
            logger.info("Saving all images to {}".format(savedir))
        elif not isinstance(savefig,str) and not isinstance(savefig,bool):
            valid = False      
            
            
        try:
            packages = _powerlaw_packages(params[PL_PACKAGE])
            for flag in (ALL_PREFIXES, ENABLE_STATS, TAIL_STATS):
                if not isinstance(params.get(flag, False), (bool, np.bool_)):
                    raise ValueError(f"Invalid {flag}. Use True or False.")
            if not packages:
                if params.get(FIX_FINGERS) or params.get(XMAX) is not None or params.get(XMIN_MAX) is not None:
                    raise ValueError("Cannot use fix_fingers, xmax or xmin_max with pl_package=None.")
                if params.get(FIT) not in (PL, POWER_LAW) or params.get(PL_BACKEND, 'cpu') != 'cpu':
                    raise ValueError("Cannot select a fit or pl_backend with pl_package=None.")
            if params.get("silverstein_init") is not None and SILVERSTEIN_POWERLAW_PACKAGE not in packages:
                raise ValueError("silverstein_init requires pl_package='silverstein'")
        except ValueError as error:
            logger.error(str(error))
            if raise_on_error:
                raise
            return False
        for package in packages:
            if not WeightWatcher._valid_powerlaw_params(params, package, raise_on_error):
                return False

        intra = params[INTRA]
        if intra:
            if params[RANDOMIZE] or params[VECTORS]:
                logger.fatal("Can not set intra=True with randomize=True or vectors=True at this time")
                valid = False

        start_ids = params[START_IDS]
        if start_ids < 0: #not in [0,1]:
            logger.fatal(f"Layer Ids must start at 0 or 1, start_ids={start_ids}")
            valid = False

        inverse = params[INVERSE]
        if inverse:
            for theParam in [VECTORS]:
                if params[theParam]:
                    logger.fatal(f"Sorry, the {theParam} option is not yet available when using inverse=True")
                    valid = False

        return valid

    @staticmethod
    def _valid_powerlaw_params(params, pl_package, raise_on_error):
        """Check shared options against each requested estimator before model access."""
        fix_fingers = normalize_fix_fingers(params[FIX_FINGERS])
        xmax = params[XMAX]
        fit_type = params[FIT]
        max_fingers = params[MAX_FINGERS]
        backend = params.get(PL_BACKEND, 'cpu')
        if pl_package in JOINT_POWERLAW_PACKAGES:
            try:
                validate_joint_options(
                    pl_package, fit=fit_type, fix_fingers=fix_fingers, xmax=xmax,
                    max_fingers=max_fingers, finger_thresh=params[FINGER_THRESH],
                    xmin_max=params.get(XMIN_MAX), inverse=params.get(INVERSE),
                    intra=params.get(INTRA), backend=backend,
                    fix_alpha=params.get('silverstein_fix_alpha', False))
            except ValueError:
                if raise_on_error:
                    raise
                return False
        elif pl_package in (WW_POWERLAW_PACKAGE, POWERLAW_PACKAGE):
            # Keep the historical WWFit and external powerlaw option sets.
            reason = None
            if backend != 'cpu':
                reason = f"pl_backend={backend!r} requires sharp_mp or silverstein"
            elif fix_fingers and fix_fingers not in (XMIN_PEAK, CLIP_XMAX):
                reason = f"unknown fix_fingers={fix_fingers!r}"
            elif fix_fingers and isinstance(xmax, int) and xmax is not False:
                reason = f"cannot combine fix_fingers and xmax={xmax!r}"
            elif fix_fingers and max_fingers is not None and max_fingers < 1:
                reason = f"max_fingers={max_fingers!r} must be positive"
            elif fit_type not in (PL, TPL, E_TPL, POWER_LAW, TRUNCATED_POWER_LAW):
                reason = f"unknown fit={fit_type!r}"
            elif fit_type == E_TPL and fix_fingers == CLIP_XMAX:
                reason = "E_TPL uses xmin_peak and cannot be combined with clip_xmax"
            elif xmax not in (None, XMAX_FORCE) and (not isinstance(xmax, int) or xmax == 0):
                reason = f"xmax={xmax!r} must be None, 'force' or a nonzero integer"
            elif pl_package == WW_POWERLAW_PACKAGE:
                if xmax == XMAX_FORCE or fit_type not in (PL, POWER_LAW):
                    reason = f"fit={fit_type!r}, xmax={xmax!r} requires pl_package='powerlaw'"
            if reason:
                message = f"Invalid option for pl_package={pl_package!r}. {reason}"
                logger.error(message)
                if raise_on_error:
                    raise ValueError(message)
                return False
        else:
            message = f"Invalid option pl_package={pl_package!r}. Choose ww, powerlaw, sharp_mp or silverstein."
            logger.error(message)
            if raise_on_error:
                raise ValueError(message)
            return False
        return True

    def normalize_params(self, params):
        """Reset params to allow some syntactic sugar in the inputs"""
        params[FIX_FINGERS] = normalize_fix_fingers(params.get(FIX_FINGERS))

        fit_type = params[FIT]
        if fit_type==PL:
            params[FIT]=POWER_LAW
        elif fit_type==TPL:
            params[FIT]=TRUNCATED_POWER_LAW
        elif fit_type==E_TPL:
            params[FIT]=TRUNCATED_POWER_LAW
            params[FIX_FINGERS]=XMIN_PEAK

            
        # this may not work
        if params[CHANNELS_STR] and params[CHANNELS_STR] == FIRST:
             params[CHANNELS_STR]=CHANNELS.FIRST
        elif params[CHANNELS_STR] and params[CHANNELS_STR] == LAST:
             params[CHANNELS_STR]=CHANNELS.LAST
            
        return params
    
#      # @deprecated
#     def print_results(self, results=None):
#         self.compute_details(results=results)
# 
#     # @deprecated
#     def get_details(self, results=None):
#         """
#         Deprecated: returns a pandas dataframe with details for each layer
#         """
#         return self.details
    
    
 # not used yet   


    # not used
    def normalize_evals(self, evals, N, M):
        """Normalizee evals matrix by 1/N"""
        logger.debug(" normalzing evals, N, M {},{},{}".format(N, M))
        return evals / N

    def glorot_norm_fix(self, W, N, M, rf_size):
        """Apply Glorot Normalization Fix """

        kappa = np.sqrt(2 / ((N + M) * rf_size))
        W = W / kappa
        return W , 1/kappa

#     def pytorch_norm_fix(self, W, N, M, rf_size):
        """Apply pytorch Channel Normalization Fix

        see: https://chsasank.github.io/vision/_modules/torchvision/models/vgg.html
        """

        kappa = np.sqrt(2 / (N * rf_size))
        W = W / kappa
        return W 

    def glorot_norm_check(self, W, N, M, rf_size,
                   lower=0.5, upper=1.5):
        """Check if this layer needs Glorot Normalization Fix"""

        kappa = np.sqrt(2 / ((N + M) * rf_size))
        norm = np.linalg.norm(W)

        check1 = norm / np.sqrt(N * M)
        check2 = norm / (kappa * np.sqrt(N * M))
        
        if (rf_size > 1) and (check2 > lower) and (check2 < upper):   
            return check2, True
        elif (check1 > lower) & (check1 < upper): 
            return check1, True
        else:
            if rf_size > 1:
                return check2, False
            else:
                return check1, False
    
    def random_eigenvalues(self, Wmats, n_comp, num_replicas=1, params=None):
        """Compute the eigenvalues for all weights of the NxM skipping layer, num evals sized weight matrices (N >= M), 
            combined into a single, sorted, numpy array.  
    
        see: combined_eigenvalues()
        
         """
        
        if params is None: params = DEFAULT_PARAMS.copy()
         
        normalize = params[NORMALIZE]
        glorot_fix = params[GLOROT_FIX]
        conv2d_norm = params[CONV2D_NORM]  # True
         
        all_evals = []

        logger.debug("generating {} replicas for each W of the random eigenvalues".format(num_replicas))
        for num in range(num_replicas):
            count = len(Wmats)
            for  W in Wmats:
    
                M, N = np.min(W.shape), np.max(W.shape)
                Q = N / M
               
                Wrand = W.flatten()
                np.random.shuffle(Wrand)
                W = Wrand.reshape(W.shape)
                W = W.astype(float)
                logger.debug("Running Randomized Full SVD")
                sv = svd_vals(W, method=params[SVD_METHOD])
                sv = sv.flatten()
                sv = np.sort(sv)[-n_comp:]    
                
                if params.get("_singular_attention"):
                    evals = sv
                elif params[INTRA]:
                    evals = sv
                    sv = np.sqrt(sv)
                else:
                    evals = sv * sv 
                all_evals.extend(evals)
                
        if params[INVERSE]:
            all_evals = 1.0/np.array(all_evals)
        else:
            all_evals = np.array(all_evals)
                                       
        return np.sort(all_evals)
   
    def plot_random_esd(self, ww_layer, params=None):
        """Plot histogram and log histogram of ESD and randomized ESD"""
          
        if params is None: params = DEFAULT_PARAMS.copy()
        
        savefig = params[SAVEFIG]
        savedir = params[SAVEDIR]

        layer_id = ww_layer.layer_id
        plot_id = ww_layer.plot_id
        evals = ww_layer.evals
        rand_evals = ww_layer.rand_evals
        longname = ww_layer.longname or ""
        layer_label = self._append_longname("Layer {} {}".format(ww_layer.layer_id, ww_layer.name), longname)
        title = f"{layer_label}: ESD & Random ESD"
          
        nonzero_evals = evals[evals > 0.0]
        nonzero_rand_evals = rand_evals[rand_evals > 0.0]
        max_rand_eval = np.max(rand_evals)

        plt.hist((nonzero_evals), bins=100, density=True, color='g', label='original')
        plt.hist((nonzero_rand_evals), bins=100, density=True, color='r', label='random', alpha=0.5)
        plt.axvline(x=(max_rand_eval), color='orange', label='max rand')
        plt.title(title)   
        plt.xlabel(r" Eigenvalues $(\lambda)$")               
        plt.legend()
        if savefig:
            #plt.savefig("ww.layer{}.esd.png".format(layer_id))
            save_fig(plt, "randesd1", plot_id, savedir)
        plt.show(); plt.clf()

        plt.hist(np.log10(nonzero_evals), bins=100, density=True, color='g', label='original')
        plt.hist(np.log10(nonzero_rand_evals), bins=100, density=True, color='r', label='random', alpha=0.5)
        plt.axvline(x=np.log10(max_rand_eval), color='orange', label='max rand')
        title = f"{layer_label}: Log10 ESD & Random ESD"
        plt.title(title)   
        plt.xlabel(r"Log10 Eigenvalues $(log_{10}\lambda)$")               
        plt.legend()
        if savefig:
            #plt.savefig("ww.layer{}.randesd.2.png".format(layer_id))
            save_fig(plt, "randesd2", plot_id, savedir)
        plt.show(); plt.clf()
        

    def _sharp_mp_result(self, evals, fit, error, omit_top, plot, layer_name,
                         plot_id, savedir, savefig, details):
        """Report and plot only the selected Slope-MP fit."""
        from .WW_sharp_mp import mixture_density

        if details is None:
            details = {}
        details.update({
            "sharp_mp_converged": False, "sharp_mp_error": "",
            "sharp_mp_candidate_alpha": np.nan, "sharp_mp_alpha_at_bound": False,
            "sharp_mp_q": np.nan, "sharp_mp_bulk_mean": np.nan,
            "sharp_mp_tail_weight": np.nan, "sharp_mp_tail_onset": np.nan,
            "sharp_mp_bulk_ks": np.nan, "sharp_mp_cdf_rmse": np.nan,
            "sharp_mp_slope_rmse": np.nan, "sharp_mp_score": np.nan,
            "sharp_mp_overlap": np.nan, "sharp_mp_count_above_onset": -1,
            "sharp_mp_posterior_k": -1, "sharp_mp_top_k": -1,
            "sharp_mp_omitted_top": 0,
            "pl_backend_used": "unresolved", "pl_fit_precision": "",
        })

        details["sharp_mp_omitted_top"] = omit_top
        failed = (-1, -1, -1, -1, -1, np.nan, -1, 0, -1, FAILED, "")
        if error is not None:
            details["sharp_mp_error"] = str(error)
            logger.warning("Sharp MP fit failed: %s", error)
            return failed

        row = fit.row
        details.update({
            "pl_backend_used": row["fit_backend"], "pl_fit_precision": row["fit_precision"],
            "sharp_mp_converged": row["converged"],
            "sharp_mp_candidate_alpha": row["alpha"],
            "sharp_mp_alpha_at_bound": row["alpha_at_bound"],
            "sharp_mp_q": row["q"], "sharp_mp_bulk_mean": row["bulk_mean"],
            "sharp_mp_tail_weight": row["tail_weight"],
            "sharp_mp_tail_onset": row["tail_onset"],
            "sharp_mp_bulk_ks": row["bulk_weighted_ks"],
            "sharp_mp_cdf_rmse": row["cdf_rmse"],
            "sharp_mp_slope_rmse": row["slope_rmse"],
            "sharp_mp_score": row["score"], "sharp_mp_overlap": row["overlap"],
            "sharp_mp_count_above_onset": row["count_above_onset"],
            "sharp_mp_posterior_k": row["posterior_k"],
            "sharp_mp_top_k": row["k"],
        })

        if not fit.valid:
            details["sharp_mp_error"] = ("Solver did not converge" if not row["converged"]
                                         else "Insufficient posterior-selected tail modes")
            logger.warning("Sharp MP fit failed: %s", details["sharp_mp_error"])
            return failed

        alpha, xmin, D = fit.alpha, fit.xmin, fit.D
        warning = ""
        if alpha < OVER_TRAINED_THRESH:
            warning = OVER_TRAINED
        elif alpha > UNDER_TRAINED_THRESH:
            warning = UNDER_TRAINED

        if plot:
            x = np.sort(np.asarray(evals, dtype=float))[::-1][omit_top:]
            x = x[x > max(x[0], 1e-300) * 1e-12]
            if len(x) > 1 and x[-1] < x[0]:
                bins = np.geomspace(x[-1], x[0], min(100, len(x)) + 1)
                grid = np.unique(np.r_[np.geomspace(x[-1], x[0], 512), xmin])
                bulk, tail = mixture_density(grid, row)
                plt.hist(x, bins=bins, density=True, alpha=.3, label="ESD")
                for density, label in ((bulk, "MP bulk"), (tail, "Pareto component"),
                                       (bulk + tail, "Joint fit")):
                    mask = np.isfinite(density) & (density > 0)
                    if np.any(mask):
                        plt.plot(grid[mask], density[mask], label=label)
                plt.axvline(xmin, color="red", linestyle="--", label="Fitted onset")
                plt.xscale("log")
                plt.yscale("log")
                plt.title("Sharp MP: {} (alpha={:.3f})".format(layer_name, alpha))
                plt.legend()
                if savefig:
                    save_fig(plt, "esd", plot_id, savedir)
                plt.show()
                plt.clf()

        # No MLE standard error is reported for a slope estimate. The fitted
        # onset and posterior-selected count are intentionally distinct.
        return (alpha, -1, xmin, fit.xmax, D, fit.sigma, row["posterior_k"],
                0, -1, SUCCESS, warning)

    def _silverstein_result(self, evals, fit, error, omit, plot, layer_name,
                            plot_id, savedir, savefig, details, init=None,
                            objective='cdf', fix_alpha=False, onset_l2=0., include_spectral=True):
        """Adapt the correlated population fit without relabeling its onset."""
        from .WW_silverstein import NoValidStarts, _rank_profile

        if details is None:
            details = {}
        grid_keys = ('grid_ad', 'grid_null_ad', 'grid_null_model', 'grid_candidates')
        if init and init.get('method') == 'full_ad':
            details.update(silverstein_grid_ad=np.nan, silverstein_grid_null_ad=np.nan,
                           silverstein_grid_null_model='', silverstein_grid_candidates=0)
        else:
            for key in grid_keys:
                details.pop('silverstein_' + key, None)
        details.update({
            'silverstein_converged': False, 'silverstein_error': '',
            'silverstein_objective': objective,
            'silverstein_alpha_fixed': fix_alpha, 'silverstein_onset_l2': onset_l2,
            'silverstein_penalty_cost': np.nan, 'silverstein_data_cost': np.nan,
            'silverstein_init_source': '', 'silverstein_init_raw': np.nan,
            'silverstein_init_clipped': False,
            'silverstein_alpha_init': np.nan, 'silverstein_fraction_init': np.nan,
            'silverstein_scale_init': np.nan, 'silverstein_onset_ratio_init': np.nan,
            'silverstein_alpha_center': np.nan, 'silverstein_fraction_center': np.nan,
            'silverstein_scale_center': np.nan, 'silverstein_onset_ratio_center': np.nan,
            'silverstein_tail_ks': np.nan, 'silverstein_tail_count': 0,
            'silverstein_cost': np.nan,
            'silverstein_n_starts': 0, 'silverstein_n_valid_starts': 0,
            'silverstein_alpha_spread': np.nan,
            'silverstein_population_alpha': np.nan,
            'silverstein_alpha_at_bound': False,
            'silverstein_population_scale': np.nan,
            'silverstein_population_onset': np.nan,
            'silverstein_population_fraction': np.nan,
            'silverstein_population_k': -1,
            'silverstein_empirical_cutoff': np.nan,
            'silverstein_q': np.nan, 'silverstein_cdf_ks': np.nan,
            'silverstein_cdf_rmse': np.nan, 'silverstein_score': np.nan,
            'silverstein_omitted_top': 0,
            'pl_backend_used': 'unresolved', 'pl_fit_precision': '',
        })
        details['silverstein_omitted_top'] = omit
        failed = (-1, -1, -1, -1, -1, np.nan, -1, 0, -1, FAILED, '')
        try:
            # Retain rank diagnostics even when initialization or optimization fails.
            sample, profile = _rank_profile(evals, omit, include_spectral=include_spectral)
            details.update({'silverstein_' + key: value for key, value in profile.items()})
        except (ValueError, FloatingPointError, OverflowError) as exc:
            if error is None:
                error = exc
        if error is not None:
            if isinstance(error, NoValidStarts):
                for key, value in error.diagnostics.items():
                    details['silverstein_' + key] = value
            details['silverstein_error'] = str(error)
            logger.warning('Silverstein fit failed: %s', error)
            return failed

        row = fit.row
        for key in ('init_source', 'init_raw', 'init_clipped',
                    'alpha_fixed', 'onset_l2', 'penalty_cost', 'data_cost',
                    'alpha_init', 'fraction_init', 'scale_init', 'onset_ratio_init',
                    'alpha_center', 'fraction_center', 'scale_center', 'onset_ratio_center',
                    'tail_ks', 'tail_count', 'cost', 'n_starts', 'n_valid_starts', 'alpha_spread',
                    'converged', 'population_alpha', 'alpha_at_bound',
                    'population_scale', 'population_onset', 'population_fraction',
                    'empirical_cutoff', 'q', 'cdf_ks', 'cdf_rmse', 'score'):
            details['silverstein_' + key] = row[key]
        for key in grid_keys:
            if key in row:
                details['silverstein_' + key] = row[key]
        details.update(silverstein_population_k=row['k'],
                       pl_backend_used=row['fit_backend'],
                       pl_fit_precision=row['fit_precision'])
        if plot:
            x = sample
            plt.step(x, np.arange(1, len(x) + 1) / len(x), where='post', label='Resolved empirical CDF')
            z, F = row['cdf_x'], row['cdf']
            mask = (z > 0) & (z >= x[0] * .5) & (z <= x[-1] * 2)
            plt.plot(z[mask], F[mask], label='Silverstein CDF')
            plt.axvline(row['empirical_cutoff'], color='red', linestyle='--',
                        label='Empirical rank cutoff')
            plt.xscale('log')
            plt.title('Silverstein: {} (population alpha={:.3f})'.format(layer_name, row['alpha']))
            plt.legend()
            if savefig:
                save_fig(plt, 'esd', plot_id, savedir)
            plt.show()
            plt.clf()
        # D is full-spectrum KS, not a tail KS; xmin is the empirical top-k
        # cutoff for vector classification, not the population onset.
        return (fit.alpha, -1, fit.xmin, fit.xmax, fit.D, fit.sigma,
                row['k'], 0, -1, SUCCESS, '')

    def fit_powerlaw(self, evals, xmin=None, xmax=None, plot=True, layer_name="", layer_id=0, plot_id=0, \
                     sample=False, sample_size=None,  savedir=DEF_SAVE_DIR, savefig=True, \
                     thresh=EVALS_THRESH,\
                     fix_fingers=False, finger_thresh=DEFAULT_FINGER_THRESH, xmin_max=None, max_fingers=DEFAULT_MAX_FINGERS, \
                     fit_type=POWER_LAW, pl_package=DEFAULT_POWERLAW_PACKAGE,
                     matrix_shape=None, sharp_mp_details=None,
                     silverstein_details=None, pl_backend='cpu', silverstein_init=None,
                     silverstein_objective='cdf', silverstein_fix_alpha=False,
                     silverstein_onset_l2=0., *, include_spectral=True):
        """Fit a spectrum of squared singular values.

        The default MLE needs no matrix shape. For Slope-MP, supply
        pl_package="sharp_mp" and the original matrix_shape=(M, N).
        fix_fingers=True and 'clip_xmax' select the same optional refit.
        The joint estimators require the full spectrum and automatic onset.
        For manual omissions pass a nonzero integer xmax instead.
        Direct Silverstein diagnostics include the original spectrum's rank
        statistics. The layer visitor sets include_spectral=False because
        apply_spectral_methods already computed them for the complete layer.
        """

        if pl_package is None or isinstance(pl_package, (list, tuple, np.ndarray)):
            raise ValueError("fit_powerlaw requires one pl_package. Use analyze() for multiple estimators.")
        if silverstein_init is not None:
            if pl_package != SILVERSTEIN_POWERLAW_PACKAGE:
                raise ValueError("silverstein_init requires pl_package='silverstein'")
            from .WW_silverstein import validate_init
            silverstein_init = validate_init(silverstein_init)
        fix_fingers = normalize_fix_fingers(fix_fingers)
        if pl_package in JOINT_POWERLAW_PACKAGES:
            validate_joint_options(
                pl_package, fit=fit_type, fix_fingers=fix_fingers, max_fingers=max_fingers,
                finger_thresh=finger_thresh, xmin=xmin, xmin_max=xmin_max, xmax=xmax,
                sample=sample, sample_size=sample_size, thresh=thresh, backend=pl_backend,
                fix_alpha=silverstein_fix_alpha)
            if matrix_shape is None:
                raise ValueError('matrix_shape is required for joint fits. Supply (M, N) '
                                 'or choose pl_package="ww" for MLE.')
            options = dict(pl_package=pl_package, matrix_shape=matrix_shape, pl_backend=pl_backend)
            if pl_package == SILVERSTEIN_POWERLAW_PACKAGE:
                options['silverstein_options'] = dict(
                    init=silverstein_init, objective=silverstein_objective,
                    fix_alpha=silverstein_fix_alpha, onset_l2=silverstein_onset_l2)
                if not include_spectral:
                    options['silverstein_options']['include_spectral'] = False
            # The same dispatcher fits the baseline and every clipped candidate.
            # Only the selected result reaches plotting, layer metrics and ERG.
            fit = raw = error = None
            num_fingers = 0
            try:
                if fix_fingers == CLIP_XMAX:
                    fit, num_fingers, raw = fit_clipped_powerlaw(
                        evals, max_fingers=max_fingers, finger_thresh=finger_thresh, **options)
                else:
                    fit = pl_fit(evals, xmax=xmax, **options)
            except (ValueError, FloatingPointError, OverflowError) as exc:
                error = exc
            omitted = num_fingers or abs(int(xmax or 0))
            args = (evals, fit, error, omitted, plot, layer_name, plot_id, savedir, savefig)
            if pl_package == SILVERSTEIN_POWERLAW_PACKAGE:
                result = self._silverstein_result(*args, silverstein_details,
                                                  **options['silverstein_options'])
            else:
                result = self._sharp_mp_result(*args, sharp_mp_details)
            if raw is not None and result[-2] == SUCCESS:
                return (*result[:7], num_fingers, raw.alpha, *result[9:])
            return result
        if pl_backend != 'cpu':
            raise ValueError('pl_backend is only supported for sharp_mp and silverstein')

        status = None
        
        # defaults for failed status
        alpha = -1
        Lambda = -1
        D = -1
        sigma = -1
        xmin = -1  # not set / error
        num_pl_spikes = -1
        best_fit = UNKNOWN
        fit = None
        num_fingers = 0
        
        raw_fit = None # only for fix fingers
        
        fit_entropy = -1
        
        # check    
        num_evals = len(evals)
        logger.debug("fitting {} on {} eigenvalues".format(fit_type, num_evals))

        # if num_evals < MIN_NUM_EVALS:  # 10 , really 50
        #     logger.warning("not enough eigenvalues, stopping")
        #     status = FAILED
        #     return alpha, Lambda, xmin, xmax, D, sigma, num_pl_spikes, best_fit, status
                          
        # if Power law, Lambda=-1 
        distribution = POWER_LAW
        if fit_type==TRUNCATED_POWER_LAW:
            distribution = 'truncated_power_law'
            
        
        # TODO: replace this with a robust sampler / estimator
        # requires a lot of refactoring below
        if sample and  sample_size is None:
            logger.info("setting sample size to default MAX_NUM_EVALS={}".format(MAX_NUM_EVALS))
            sample_size = MAX_NUM_EVALS
            
        if sample and num_evals > sample_size:
            logger.warning("samping not implemented in production yet")
            logger.info("chosing {} eigenvalues from {} ".format(sample_size, len(evals)))
            evals = np.random.choice(evals, size=sample_size)
                    
        if xmax == XMAX_FORCE:
            logger.info("forcing xmax, alpha may be over-estimated")
            xmax = np.max(evals)
        elif isinstance(xmax, int):
            xmax = np.abs(xmax)
            if xmax > len(evals)/2:
                logger.warning("xmax is too large, stopping")
                status = FAILED
            else:
                logger.info(f"clipping off {xmax} top eigenvalues")
                evals = evals[:-xmax] 
                xmax = None
        else:
            logger.debug("xmax not set, fast PL method in place")
            xmax = None
                        
        if fix_fingers==XMIN_PEAK:
            logger.info("fix the fingers by setting xmin to the peak of the ESD")
            try:
                nz_evals = evals[evals > thresh]
                num_bins = 100  # np.min([100, len(nz_evals)])
                h = np.histogram(np.log10(nz_evals), bins=num_bins)
                ih = np.argmax(h[0])
                xmin2 = 10 ** h[1][ih]
                if xmin_max is None:
                    xmin_max = 1.5 * xmin2 
                elif xmin_max <  0.95 * xmin2:
                    logger.fatal("XMIN max is too small, stopping  ")  
                    
                if pl_package!=POWERLAW_PACKAGE:
                    logger.fatal(f"Only  {POWERLAW_PACKAGE} supports fix_fingers, pl_package mis-specified, {pl_package}")
                    
                xmin_range = (np.log10(0.95 * xmin2), xmin_max)
                logger.info(f"using new XMIN RANGE {xmin_range}")
                fit = pl_fit(data=nz_evals, xmin=xmin_range, xmax=xmax, verbose=False, distribution=distribution, pl_package=pl_package)  
                status = SUCCESS 
            except ValueError as err:
                logger.warning(str(err))
                status = FAILED
            except Exception as err:
                logger.warning(str(err))
                status = FAILED
                
        elif fix_fingers==CLIP_XMAX:
            logger.info(f"fix the fingers by fitting a clipped power law using pl_package = {pl_package}, xmax={xmax}")
            try:
                nz_evals = evals[evals > thresh]
                if max_fingers is None or max_fingers < 0 or max_fingers < (1/2)*len(evals):
                    max_fingers = DEFAULT_MAX_FINGERS
                logger.debug(f"max_fingers = {MAX_FINGERS}")
                    
                fit, num_fingers, raw_fit = fit_clipped_powerlaw(nz_evals, xmax=xmax, max_fingers=max_fingers, finger_thresh=finger_thresh, \
                                                        logger=logger, plot=plot,  pl_package=pl_package)  
                status = SUCCESS 
            except ValueError as err:
                logger.warning(str(err))
                status = FAILED
            except Exception as err:
                logger.warning(str(err))
                status = FAILED
             
        elif xmin is None or xmin == -1: 
            logger.info(f"Running powerlaw.Fit no xmin, xmax={xmax}. distribution={distribution} pl_package={pl_package}")
            try:
                nz_evals = evals[evals > thresh]
                fit = pl_fit(data=nz_evals, xmax=xmax, verbose=False, distribution=distribution, pl_package=pl_package) 
                status = SUCCESS 
            except ValueError as err:
                logger.warning(str(err))
                status = FAILED
            except Exception as err:
                logger.warning(str(err))
                status = FAILED

        else: 
            #logger.debug("POWERLAW DEFAULT XMIN SET ")
            try:
                fit = pl_fit(data=evals, xmin=xmin,  verbose=False, distribution=distribution, pl_package=pl_package)  
                status = SUCCESS 
            except ValueError as err:
                logger.warning(str(err))
                status = FAILED
            except Exception as  err:
                logger.warning(str(err))
                status = FAILED
                    
        if fit is None or fit.alpha is None or np.isnan(fit.alpha):
            logger.warning("Power law fit failed")

            status = FAILED
            
        if status == FAILED:
            logger.warning("Power law fit failed. Skipping fit plots.")
        else:
            alpha = fit.alpha 
            D = fit.D
            sigma = fit.sigma
            xmin = fit.xmin
            xmax = fit.xmax
            num_pl_spikes = len(evals[evals>=fit.xmin])
            if fit_type==TRUNCATED_POWER_LAW:
                alpha = fit.truncated_power_law.alpha
                Lambda = fit.truncated_power_law.Lambda
                
            #logger.debug("finding best distribution for fit, TPL or other ?")
            # we stil check againsgt TPL, even if using PL fit
            # all_dists = [TRUNCATED_POWER_LAW, POWER_LAW, LOG_NORMAL]#, EXPONENTIAL]
            # Rs = [0.0]
            # dists = [POWER_LAW]
            # for dist in all_dists[1:]:
            #     R, p = pl_compare(fit, dist)
            #     if R > 0.1 and p > 0.05:
            #         dists.append(dist)
            #         Rs.append(R)
            #         logger.debug("compare dist={} R={:0.3f} p={:0.3f}".format(dist, R, p))
            # best_fit = dists[np.argmax(Rs)]
            
            #fit_entropy = line_entropy(fit.Ds)

        if plot and status == SUCCESS:
            min_evals_to_plot = (xmin/100)

            fig2 = fit.plot_pdf(color='b', linewidth=0) # invisbile
            fig2 = fit.plot_pdf(color='r', linewidth=2)
            if fit_type==POWER_LAW:
                if pl_package == WW_POWERLAW_PACKAGE:
                    fit.plot_power_law_pdf(color='r', linestyle='--', ax=fig2)
                else:
                    fit.power_law.plot_pdf(color='r', linestyle='--', ax=fig2)

            else:
                fit.truncated_power_law.plot_pdf(color='r', linestyle='--', ax=fig2)

            evals_to_plot = evals[evals>min_evals_to_plot]
            plot_loghist(evals_to_plot, bins=100, xmin=xmin)
            title = "Log-Log ESD for {}\n".format(layer_name) 
            
            title = title + r"$\alpha=${0:.3f}; ".format(alpha) + \
                r'$D_{KS}=$'+"{0:.3f}; ".format(D) + \
                r"$\lambda_{min}=$"+"{0:.3f} ".format(xmin) + \
                r"$\sigma=$"+"{0:.3f}".format(sigma) + "\n"

            plt.title(title)
            plt.legend()
            if savefig:
                #plt.savefig("ww.layer{}.esd.png".format(layer_id))
                save_fig(plt, "esd", plot_id, savedir)
            plt.show(); plt.clf()
                
    
            # plot eigenvalue histogram
            num_bins = 100  # np.min([100,len(evals)])
            plt.hist(evals_to_plot, bins=num_bins, density=True)
            title = "Lin-Lin ESD for {}".format(layer_name) 
            plt.title(title)
            plt.axvline(x=fit.xmin, color='red', label=r'$\lambda_{xmin}$')
            plt.legend()
            if savefig:
                #plt.savefig("ww.layer{}.esd2.png".format(layer_id))
                save_fig(plt, "esd2", plot_id, savedir)
            plt.show(); plt.clf()

            # plot log eigenvalue histogram
            nonzero_evals = evals_to_plot[evals_to_plot > 0.0]
            plt.hist(np.log10(nonzero_evals), bins=100, density=True)
            title = "Log-Lin ESD for {}".format(layer_name) 
            plt.title(title)
            plt.axvline(x=np.log10(fit.xmin), color='red', label=r'$\lambda_{xmin}$')
            plt.axvline(x=np.log10(fit.xmax), color='orange',  label=r'$\lambda_{xmax}$')
            plt.legend()
            if savefig:
                #plt.savefig("ww.layer{}.esd3.png".format(layer_id))
                save_fig(plt, "esd3", plot_id, savedir)
            plt.show(); plt.clf()
    
            # plot xmins vs D
            
            plt.plot(fit.xmins, fit.Ds, label=r'$D_{KS}$')
            plt.axvline(x=fit.xmin, color='red', label=r'$\lambda_{xmin}$')
            #plt.plot(fit.xmins, fit.sigmas / fit.alphas, label=r'$\sigma /\alpha$', linestyle='--')
            plt.xlabel(r'$x_{min}$')
            plt.ylabel(r'$D_{KS}$')
            title = r'$D_{KS}$'+ ' vs.' + r'$x_{min},\;\lambda_{xmin}=$'
            plt.title(title+"{:0.3}".format(fit.xmin))
            plt.legend()

            #ax = plt.gca().twinx()
            #ax.plot(fit.xmins, fit.alphas, label=r'$\alpha(xmin)$', color='g')
            #ax.set_ylabel(r'$\alpha$')
            #ax.legend()
            
            if savefig:
                save_fig(plt, "esd4", plot_id, savedir)
                #plt.savefig("ww.layer{}.esd4.png".format(layer_id))
            plt.show(); plt.clf() 
            
            
            plt.plot(fit.xmins, fit.alphas, label=r'$\alpha(xmin)$')
            plt.axvline(x=fit.xmin, color='red', label=r'$\lambda_{xmin}$')
            plt.xlabel(r'$x_{min}$')
            plt.ylabel(r'$\alpha$')
            title = r'$\alpha$' + ' vs.' + r'$x_{min},\;\lambda_{xmin}=$'
            plt.title(title+"{:0.3}".format(fit.xmin))
            plt.legend()
            if savefig:
                save_fig(plt, "esd5", plot_id, savedir)
                #plt.savefig("ww.layer{}.esd5.png".format(layer_id))
                
                                
            plt.show(); plt.clf() 

        raw_alpha = -1
        if raw_fit is not None:
            raw_alpha = raw_fit.alpha
            
        warning = ""   
        if alpha < OVER_TRAINED_THRESH:
            warning = OVER_TRAINED
        elif alpha > UNDER_TRAINED_THRESH:
            warning = UNDER_TRAINED
            
        return alpha, Lambda, xmin, xmax, D, sigma, num_pl_spikes, num_fingers, raw_alpha, status, warning
    
    
    def get_ESD(self, model=None, layer=None, random=False, params=None,
                    attention_blocks=False, attention_spectrum="squared",
                    num_heads=None, num_kv_heads=None, attention_rotation=None, start_ids=None, mlp_blocks=None):
        """Get the ESD (empirical spectral density) for the layer, specified by id or name)"""
        
        if params is None: params = DEFAULT_PARAMS.copy()
        if start_ids is not None:
            params = {**params, START_IDS: start_ids}
        
        self.set_model_(model)          
        
        if (attention_blocks or mlp_blocks is not None or attention_spectrum != "squared"
                or num_heads is not None or num_kv_heads is not None or attention_rotation is not None):
            from .attention import lookup
            ww_layer = lookup(self, layer, params, attention_blocks, attention_spectrum,
                              num_heads, num_kv_heads, attention_rotation, full_product=random,
                              mlp_blocks=mlp_blocks)
            if ww_layer is None:
                return []
            if random:
                self.apply_random_esd(ww_layer, ww_layer.params)
                return ww_layer.rand_evals
            self.apply_esd(ww_layer, ww_layer.params)
            return ww_layer.evals
        details = self.describe(model=self.model, start_ids=params.get(START_IDS, DEFAULT_START_ID))
        layer_ids = details['layer_id'].to_numpy()
        layer_names = details['name'].to_numpy()
        
        
        if isinstance(layer, numbers.Integral) and layer not in layer_ids:
            logger.error("Can not find layer id {} in valid layer_ids {}".format(layer, layer_ids))
            return []
        
        elif type(layer) is str and layer not in layer_names:
            logger.error("Can not find layer name {} in valid layer_names {}".format(layer, layer_names))
            return []
    
        layer_iter = WWLayerIterator(model=self.model, framework=self.framework, filters=[layer], params=params)     
        details = pd.DataFrame(columns=['layer_id', 'name'])
           
        ww_layer = next(layer_iter)
        assert(not ww_layer.skipped) 
        assert(ww_layer.has_weights)
        
        if not random:
            logger.info(f"Getting ESD for layer {layer} ; ww_layer id = {ww_layer.layer_id}")
            self.apply_esd(ww_layer, params)
            esd = ww_layer.evals
        else:
            logger.info(f"Getting Randomized ESD for layer {layer} ")
            self.apply_random_esd(ww_layer, params)
            esd = ww_layer.rand_evals

        if esd is None or len(esd)==0:
            logger.warning("No eigenvalues found for {} {}".format(ww_layer.layer_id, ww_layer.name))
                
        else:
            logger.debug("Found {} eiganvalues for {} {}".format(len(esd), ww_layer.layer_id, ww_layer.name))     
            
        return esd

    def get_Weights(self, model=None, layer=None, params=None,
                    attention_blocks=False, attention_spectrum="squared",
                    num_heads=None, num_kv_heads=None, attention_rotation=None, start_ids=None, mlp_blocks=None):
        """Get the Weights for the layer, specified by id or name)"""
        
        if params is None: params = DEFAULT_PARAMS.copy()
        if start_ids is not None:
            params = {**params, START_IDS: start_ids}
        
        self.set_model_(model) 
        
        if (attention_blocks or mlp_blocks is not None or attention_spectrum != "squared"
                or num_heads is not None or num_kv_heads is not None or attention_rotation is not None):
            from .attention import lookup
            ww_layer = lookup(self, layer, params, attention_blocks, attention_spectrum,
                              num_heads, num_kv_heads, attention_rotation, full_product=True,
                              mlp_blocks=mlp_blocks)
            return [] if ww_layer is None else ww_layer.Wmats
        details = self.describe(model=self.model, start_ids=params.get(START_IDS, DEFAULT_START_ID))
        layer_ids = details['layer_id'].to_numpy()
        layer_names = details['name'].to_numpy()
             
        if isinstance(layer, numbers.Integral) and layer not in layer_ids:
            logger.error("Can not find layer id {} in valid layer_ids {}".format(layer, layer_ids))
            return []
        
        elif type(layer) is str and layer not in layer_names:
            logger.error("Can not find layer name {} in valid layer_names {}".format(layer, layer_names))
            return []
    
        logger.info("Getting Weights for layer {} ".format(layer))

        layer_iter = WWLayerIterator(model=self.model, framework=self.framework, filters=[layer], params=params)     
        details = pd.DataFrame(columns=['layer_id', 'name'])
           
        ww_layer = next(layer_iter)
        assert(not ww_layer.skipped) 
        assert(ww_layer.has_weights)
        
        return ww_layer.Wmats
    
    
    def get_framework_layer(self, model=None, layer=None, params=None):
        """Get the underlying framework layer, specified by id or name)"""
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        self.set_model_(model) 
        
        details = self.describe(model=self.model)
        layer_ids = details['layer_id'].to_numpy()
        layer_names = details['name'].to_numpy()
             
        if isinstance(layer, numbers.Integral) and layer not in layer_ids:
            logger.error("Can not find layer id {} in valid layer_ids {}".format(layer, layer_ids))
            return []
        
        elif type(layer) is str and layer not in layer_names:
            logger.error("Can not find layer name {} in valid layer_names {}".format(layer, layer_names))
            return []
    
        logger.info("Getting Weights for layer {} ".format(layer))

        layer_iter = WWLayerIterator(model=self.model, framework=self.framework, filters=[layer], params=params)     
        details = pd.DataFrame(columns=['layer_id', 'name'])
           
        ww_layer = next(layer_iter)
        
        return ww_layer.framework_layer.layer
    
    
    def apply_norm_metrics(self, ww_layer, params=None):
        """Compatibility entry point for callers of the original visitor."""
        self.apply_spectral_methods(ww_layer, params)
        if hasattr(ww_layer, "alpha"):
            _add_alpha_metrics(ww_layer, ww_layer.log_spectral_norm, "")
        return ww_layer

    def apply_weight_statistics(self, ww_layer, params=None):
        """Measure each row's unnormalized weights once, excluding biases."""
        matrices = ww_layer.Wmats
        if params and params.get(CONV2D_FFT) and ww_layer.the_type == LAYER_TYPE.CONV2D:
            matrices = ww_layer.weights
        for key, value in weight_statistics(matrices).items():
            ww_layer.add_column(key, value)
        return ww_layer

    def apply_spectral_methods(self, ww_layer, params=None):
        """Compute shared spectral metrics once, independently of any power-law fit."""
        evals = ww_layer.evals
        norm = np.sum(evals)
        spectral_norm = np.max(evals)
        N = ww_layer.N
        # Fitting in singular units changes the fit scale, but matrix ranks
        # and entropy always use the actual singular values and their energy.
        singular = getattr(ww_layer, "spectrum_type", None) == "singular"
        sv = evals if singular else np.sqrt(evals)
        gram = np.square(evals) if singular else evals
        hard_rank = matrix_rank(sv, N)
        if spectral_norm == 0:
            # A zero matrix has no log scale or normalized spectrum.
            log_norm = log_spectral_norm = stable_rank = entropy = np.nan
        else:
            log_norm = np.log10(norm)
            log_spectral_norm = np.log10(spectral_norm)
            stable_rank = np.sum(gram) / np.max(gram) if singular else norm / spectral_norm
            entropy = matrix_entropy(sv, N)
        
        ww_layer.add_column(METRICS.NORM, norm)
        ww_layer.add_column(METRICS.LOG_NORM, log_norm)
        ww_layer.add_column(METRICS.SPECTRAL_NORM, spectral_norm)
        ww_layer.add_column(METRICS.LOG_SPECTRAL_NORM, log_spectral_norm)
        ww_layer.add_column(METRICS.STABLE_RANK, stable_rank)
        ww_layer.add_column(METRICS.MATRIX_RANK, hard_rank)
        ww_layer.add_column(METRICS.MATRIX_ENTROPY, entropy)
        for key, value in spectral_rank_metrics(gram).items():
            ww_layer.add_column(key, value)

        return ww_layer
    
    
    # TODO: add x bulk max yellow line for bulk edge for random
    def apply_plot_deltaEs(self, ww_layer, random=False, params=None, prefix=""):
        """Plot the deltas of the layer ESD, both in a sequence as a histogram (level statisitcs)"""
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        layer_id = ww_layer.layer_id
        plot_id = ww_layer.plot_id
        layer_alias = self._preferred_layer_name(ww_layer)
        layer_name = self._append_longname(f"Layer {plot_id}", layer_alias)
        
        savefig = params[SAVEFIG]
        savedir = params[SAVEDIR]

        if random:
            layer_name = "{} Randomized".format(layer_name)
            title = "Layer {} W".format(layer_name)
            evals = ww_layer.rand_evals
            color='mediumorchid'
            bulk_max = ww_layer.rand_bulk_max
        else:
            title = "Layer {} W".format(layer_name)
            evals = ww_layer.evals
            color='blue'

        # sequence of deltas    
        deltaEs = np.diff(evals)
        logDeltaEs = np.log10(deltaEs)
        x = np.arange(len(deltaEs))
        eqn = r"$\log_{10}\Delta(\lambda)$"
        plt.scatter(x,logDeltaEs, color=color, marker='.')
        
        if not random and hasattr(ww_layer, prefix + "xmin"):
            idx = np.searchsorted(evals, getattr(ww_layer, prefix + "xmin"), side="left")
            plt.axvline(x=idx, color='red', label=r'$\lambda_{xmin}$')
        elif random:
            idx = np.searchsorted(evals, bulk_max, side="left")        
            plt.axvline(x=idx, color='red', label=r'$\lambda_{+}$')

        plt.title("Log Delta Es for {}".format(layer_name))
        plt.ylabel("Log Delta Es: "+eqn)
        plt.legend()
        if savefig:  
            #plt.savefig("ww.layer{}.deltaEs.png".format(layer_id))         
            save_fig(plt, "deltaEs", plot_id, savedir)
        plt.show(); plt.clf()

        
        # level statistics (not mean adjusted because plotting log)
        plt.hist(logDeltaEs, bins=100, color=color, density=True)
        plt.title("Log Level Statisitcs for {}".format(layer_name))
        plt.ylabel("density")
        plt.xlabel(eqn)
        plt.legend()
        if savefig:  
            #plt.savefig("ww.layer{}.level-stats.png".format(layer_id))         
            save_fig(plt, "level-stats", plot_id, savedir)
        plt.show(); plt.clf()

    def apply_mp_fit(self, ww_layer, random=True, params=None):
        """Perform MP fit on random or actual random eigenvalues
        N/A yet"""

        if params is None: params = DEFAULT_PARAMS.copy()

        layer_id = ww_layer.layer_id
        plot_id = ww_layer.plot_id
        layer_alias = self._preferred_layer_name(ww_layer)
        layer_name = self._append_longname(f"Layer {plot_id}", layer_alias)
        
        savefig = params[SAVEFIG]
        savedir = params[SAVEDIR]
        plot = params[PLOT]
        
        rescale = params[RESCALE] #should be True always
        
        if random:
            layer_name = "{} Randomized".format(layer_name)
            title = "Layer {} W".format(layer_name)
            evals = ww_layer.rand_evals
            orig_evals = ww_layer.evals

            color='darkorchid'
            hist_alpha = 0.55
        else:
            title = "Layer {} W".format(layer_name)
            evals = ww_layer.evals
            orig_evals = ww_layer.evals

            color='royalblue'
            hist_alpha = 0.60

        N, M = ww_layer.N, ww_layer.M
        rf = ww_layer.rf

       # Initialize variables
        if getattr(ww_layer, "attention_pair", None):
            if not random:
                N = M = ww_layer.head_dim
            if ww_layer.spectrum_type == "singular":
                # MP edges always use Gram units, including randomized trap counts.
                evals = np.square(evals)
                if orig_evals is not None:
                    orig_evals = np.square(orig_evals)
        num_spikes, sigma_mp, mp_softrank, bulk_min, bulk_max, Wscale = -1, -1, -1, -1, -1, -1
        
        try:
            # Attempt to fit using mp_fit method
            num_spikes, sigma_mp, mp_softrank, bulk_min, bulk_max, Wscale = self.mp_fit(
                evals, N, M, rf, layer_name, layer_id, plot_id, plot, savefig, savedir, color, hist_alpha, rescale, orig_evals, randomize=random
            )
        except Exception as e:
            # Handle any exception and check for specific types
            if isinstance(e, ValueError):
                logger.warning("A ValueError occurred during mp_fit.")
            elif isinstance(e, RuntimeError):
                logger.warning("A RuntimeError occurred during mp_fit.")
            else:
                logger.warning(f"An error occurred during mp_fit: {e}")
        
        if random:
            ww_layer.add_column('rand_num_spikes', num_spikes)
            ww_layer.add_column('num_traps', num_spikes)
            ww_layer.add_column('rand_sigma_mp', sigma_mp)
            ww_layer.add_column('rand_mp_softrank', mp_softrank)
            ww_layer.add_column('rand_W_scale', Wscale)
            ww_layer.add_column('rand_bulk_max', bulk_max)
            ww_layer.add_column('rand_bulk_min', bulk_min)
        else:
            ww_layer.add_column('num_spikes', num_spikes)
            ww_layer.add_column('sigma_mp', sigma_mp)
            ww_layer.add_column('mp_softrank', mp_softrank)
            ww_layer.add_column('W_scale', Wscale)
            ww_layer.add_column('bulk_max', bulk_max)
            ww_layer.add_column('bulk_min', bulk_min)
        return 

    def mp_fit(self, evals, N, M, rf, layer_name, layer_id, plot_id, plot, savefig, savedir, color, hist_alpha, rescale, orig_evals, randomize=False):
        """Automatic MP fit to evals, compute numner of spikes and mp_softrank"""
        
        Q = N/M        
        to_plot = evals.copy()

        Wscale=1.0
        if rescale:
            Wnorm = np.sqrt(np.sum(evals))
            ### issue #60 
            #Wscale = np.sqrt(N*rf)/Wnorm
            Wscale = np.sqrt(to_plot.shape[0])/Wnorm
            #logger.info("rescaling {} ESD of W by {:0.2f}".format(layer_id, Wscale))

        to_plot = (Wscale*Wscale)*to_plot
        lambda_max = np.max(to_plot)
        
        bw = 0.1 
        s1, f1 = fit_density_with_range(to_plot, Q, bw = bw)
        sigma_mp = s1
        
        bulk_max = (s1 * (1 + 1/np.sqrt(Q)))**2
        bulk_min = (s1 * (1 - 1/np.sqrt(Q)))**2
        
        #TODO: add Tracy Widom (TW) range
        #num_spikes = len(to_plot[to_plot > bulk_max])

        TW = 1/np.sqrt(Q)*np.power(bulk_max, 2/3)*np.power(M, -2/3)
        # Original "true" TW  should be divided by `np.power(Wscale, 2*2/3)`
        # Then, the new TW should be scaled by `(Wscale**2)**2 = np.power(Wscale, 4)`. This gives 8/3
        #
        # CHM  I dont think we need this
        TW_delta = TW#  U*np.power(Wscale, 8/3)
        bulk_max_TW = bulk_max + np.sqrt(TW_delta)
                
        logger.debug("bulk_max = {:0.3f}, bulk_max_TW = {:0.3f} ".format(bulk_max,bulk_max_TW))
        num_spikes = len(to_plot[to_plot > bulk_max_TW])
        
        #issue #69
        if M > 1:
            ratio_numofSpikes  = num_spikes / (M - 1)
        else:
            ratio_numofSpikes = 0

        mp_softrank = bulk_max / lambda_max

        if Q == 1.0:
            fit_law = 'QC SSD'
            
            #TODO: set cutoff 
            #Even if the quarter circle applies, still plot the MP_fit
            if plot:
                plot_density(to_plot, Q=Q, sigma=s1, method="MP", color=color, cutoff=bulk_max_TW)#, scale=Wscale)
                plt.legend([r'$\rho_{emp}(\lambda)$', 'MP fit'])
                plt.title("MP ESD, sigma auto-fit for {}".format(layer_name))
                if savefig:
                    #plt.savefig("ww.layer{}.mpfit1.png".format(layer_id))
                    save_fig(plt, "mpfit1", plot_id, savedir)
                plt.show(); plt.clf()
            
        else:
            fit_law = 'MP ESD'
#        
        #logger.info("MP fit min_esd={:0.2f}, max_esd={:0.2f}, Q={}, s1={:0.2f} Wsc ale={:0.2f}".format(np.min(to_plot), np.max(to_plot), Q, s1, Wscale))
        sigma_mp, x, mp = plot_density_and_fit(model=None, eigenvalues=to_plot, layer_name=layer_name, layer_id=0,
                              Q=Q, num_spikes=0, sigma=s1, verbose = False, plot=plot, alpha=hist_alpha, color=color, cutoff=bulk_max_TW,
                              randomize=randomize)#, scale=Wscale)
        
        if plot:
            title = fit_law +" for layer "+layer_name+"\n Q={:0.3} ".format(Q)
            title = title + r"$\sigma_{mp}=$"+"{:0.3} ".format(sigma_mp)
            title = title + r"$\mathcal{R}_{mp}=$"+"{:0.3} ".format(mp_softrank)
            title = title + r"$\#$ spikes={}".format(num_spikes)
            plt.title(title)
            
            if savefig:
                #plt.savefig("ww.layer{}.mpfit2.png".format(layer_id))
                save_fig(plt, "mpfit2", plot_id, savedir)
            plt.show(); plt.clf()
        
            # TODO: replot on log scale, along with randomized evals
            # we might add this back in later
            
            # plt.hist(to_plot, bins=100, density=True)
            # plt.hist(to_plot, bins=100, density=True, color='red')
            #
            # orig_plot = (Wscale*Wscale)*orig_evals.copy()
            # plt.hist(orig_plot[orig_plot<5], bins=100, density=True, color='green')
            #
            # plt.plot(x, mp, linewidth=1, color='r', label="MP fit")
            # plt.title("MP fit LOG PLOT  DEBUG")
            # plt.show()

        bulk_max = bulk_max/(Wscale*Wscale)
        bulk_min = bulk_min/(Wscale*Wscale)
        return num_spikes, sigma_mp, mp_softrank, bulk_min, bulk_max, Wscale
    
    
    def smooth_W(self, W, n_comp, svd_method):
        smoothed_W = smooth_W_switch(W, n_comp, svd_method)
        logger.info("smoothed W {} -> {} n_comp={} with {}".format(W.shape, smoothed_W.shape, n_comp, svd_method))
        return smoothed_W

        
    def smooth_W_alt(self, W, n_comp, svd_method):
        """Apply the SVD Smoothing Transform to W
        if n_comp < 0, then chomp off the top n_comp eiganvalues
        """       
        
        N, M = np.max(W.shape), np.min(W.shape)

        # TODO: replace this with truncated SVD
        # can't we just apply the svd transform...test
        # keep this old method for historical comparison
        u, s, vh = svd_full(W, method=svd_method)

        # s is ordered highest to lowest
        # i.e.  
        #    s = np.array([5,4,3,2,1])
        #
        # zero out all but the first n components
        # s[2:]   [3, 2, 1] 
        #
        # zero out the last n components
        # s[:2]   [5,4]
        #
        if n_comp > 0:
            s[n_comp:]=0.0  
        else:
            s[:-n_comp]=0.0
            
        s = list(s)
        s.extend([0]*(N-M))
        s = np.array(s)
        s = np.diag(s)
        if u.shape[0] > vh.shape[0]:
          smoothed_W = np.dot(np.dot(u,s)[:N,:M],vh)
        else:
          smoothed_W = np.dot(u, np.dot(s,vh)[:M,:N])
    
        return smoothed_W
    
    
        
                

    # AUTO:  should probably use fix fingers

    def SVDSmoothing(self, model=None, percent=0.8, pool=True, layers=[], method=DETX, fit=PL, plot=False, start_ids=0, svd_method=FAST_SVD):
        """Apply the SVD Smoothing Transform to model, keeping (percent)% of the eigenvalues
        
        layers:
            List of layer ids. If empty, analyze all layers (default)
            If layer ids < 0, then skip the layers specified
            All layer ids must be > 0 or < 0
        
        pool:
            pool the eigenvalues before applying powerlaw analysis
            if pool=False, Use weightwatcher version 0.2x style iterator, which slices up Conv2D layers in N=rf matrices
        
        """
        
        self.set_model_(model)          
         
        params = DEFAULT_PARAMS.copy()
        
        params[POOL] = pool
        params[LAYERS] = layers
        # Smoothing changes weights. Keep its historical MLE rank and
        # Frobenius detX normalization, which needs no fitted exponent.
        params[PL_PACKAGE] = WW_POWERLAW_PACKAGE
        params[FIT] = fit
        params[PLOT] = False
        params[START_IDS] = start_ids

        params[SVD_METHOD] = svd_method


        if not pool:
            msg = "only pooling (not ww2x) is supported yet for SVDSmoothness, ending"
            logger.error(msg)
            raise Exception(msg)
        
        if method not in [SVD, RMT, DETX, LAMBDA_MIN]:
            logger.fatal("Unknown Smoothing method {}, stopping".format(method))
        else:
            logger.info(" Smoothing method {}".format(method))
            params[SMOOTH]=method
        
        # check framework, return error if framework not supported
        # need to access static method on  Model class

        logger.info("params {}".format(params))
        if not WeightWatcher.valid_params(params):
            msg = "Error, params not valid: \n {}".format(params)
            logger.error(msg)
            raise Exception(msg)
        params = self.normalize_params(params)
     
        #TODO: restrict to ww2x or intra
        layer_iterator = self.make_layer_iterator(model=self.model, layers=layers, params=params)         
        
        # iterate over layers
        #   naive implementation uses just percent, not the actual tail
        #   we eventually want to compute the eigenvectors and analyze them
        #   here we do SVD
        
        for ww_layer in layer_iterator:
            if not ww_layer.skipped and ww_layer.has_weights:
                logger.info("LAYER: {} {}  : {}".format(ww_layer.layer_id, ww_layer.the_type, type(ww_layer.framework_layer)))
                
                if method==LAMBDA_MIN:
                    self.apply_esd(ww_layer, params)
                    self.apply_powerlaw(ww_layer, params)
                    params['num_smooth'] = ww_layer.num_pl_spikes
                elif method==DETX:
                    self.apply_esd(ww_layer, params)
                    self.apply_detX(ww_layer, params)
                    params['num_smooth'] = ww_layer.detX_num
                elif method==RMT:
                    self.apply_esd(ww_layer, params)
                    self.apply_mp_fit(ww_layer, random=False, params=params)
                    params['num_smooth'] = ww_layer.num_spikes
                elif method==AUTO:
                    self.apply_esd(ww_layer, params)
                    self.apply_powerlaw(ww_layer, params)
                    alpha = ww_layer.alpha
                    if alpha > 6:
                        self.apply_mp_fit(ww_layer, random=False, params=params)
                        params['num_smooth'] = ww_layer.num_spikes
                    else:
                        self.apply_detX(ww_layer, params)
                        params['num_smooth'] = ww_layer.detX_num   
                    logger.info(f"SVDSmoothing alpha={alpha:0.2f} num_smooth={params['num_smooth']}")
 
                else:
                    params['num_smooth'] = int(percent*ww_layer.M*ww_layer.rf)
                    
                # TODO: do not recompute ESD if present ?
                self.apply_svd_smoothing(ww_layer, params)
        
        logger.info(f"Returning smoothed model ")
        return self.model   

    
    # TODO: add methods that use ETPL-alpha and/or DETX
        
    def apply_svd_smoothing(self, ww_layer, params=None):
        """run truncated SVD on layer weight matrices and reconstruct the weight matrices 
        keep all eigenvlues > percent*ncomp
        if percent < 0, then keep those < than percent*ncomp
        
        Note: can not handle biases yet """
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        num_smooth = params['num_smooth']
        # BUG HERE
        layer = ww_layer.framework_layer
        layer_id = ww_layer.layer_id
        plot_id = ww_layer.plot_id
        layer_name = ww_layer.name
        layer_type = ww_layer.the_type
        framework = ww_layer.framework
        channels= ww_layer.channels

        
        if framework not in [FRAMEWORK.KERAS, FRAMEWORK.PYTORCH, FRAMEWORK.ONNX, FRAMEWORK.PYSTATEDICT]:
            logger.error("Sorry, SVDSmoothing does not support this model framework ")
            return 

        if channels == CHANNELS.UNKNOWN:
            logger.error("Sorry, SVDSmoothing does not understand the channels for this layer, stopping ")
            return 
         
        M = ww_layer.M
        N = ww_layer.N
        rf = ww_layer.rf
        
        if params[SMOOTH]==RMT:
            logger.info("applying RMT method, ignoring num_smooth options")
        
        n_comp = num_smooth
        if num_smooth < 0:
            n_comp = M + num_smooth
            
        logger.info("apply truncated SVD on Layer {} {}, with nsmooth={},  keeping ncomp={} out of {}. of the singular vectors".format(layer_id, layer_name, num_smooth, n_comp, ww_layer.num_components))
                 
        # get the model weights and biases directly, converted to numpy arrays        
        has_W, old_W, has_B, old_B = ww_layer.get_weights_and_biases()
        # TODO fix biases, not working yet
       # old_B = None
        
        logger.info("LAYER TYPE  {} out of {} {} {} ".format(layer_type,LAYER_TYPE.DENSE, LAYER_TYPE.CONV1D, LAYER_TYPE.EMBEDDING))          

        if layer_type in [LAYER_TYPE.DENSE, LAYER_TYPE.CONV1D, LAYER_TYPE.EMBEDDING]:
            if num_smooth > 0:
                logger.debug("Keeping top {} singular values".format(num_smooth))
                new_W = self.smooth_W(old_W, num_smooth, svd_method=params[SVD_METHOD])
            elif num_smooth < 0:
                logger.debug("Chomping off top {} singular values".format(-num_smooth))
                new_W = self.smooth_W_alt(old_W, num_smooth, svd_method=params[SVD_METHOD])
            else:
                logger.warning("Not smoothing {} {}, ncomp=0".format(layer_id, layer_name))
                new_W  = old_W

            new_B = old_B
            # did we flip W when analyzing ?
            if new_W.shape != old_W.shape:
                new_W=new_W.T
                
            self.replace_layer_weights(layer_id, layer, new_W, new_B)

                    
        # if not ww2x, then we need to divide num_smooth / rf   
        elif layer_type == LAYER_TYPE.CONV2D:                           
            new_W = np.zeros_like(old_W)
            new_B = old_B
            
            num_smooth = int(np.ceil(num_smooth/rf))
            
            if new_B is not None:
                logger.warning("Something went wrong, Biases found for Conv2D layer, layer {} {} ".format(layer_id, layer_name))
            
            #[k,k,M,N]
            if channels == CHANNELS.FIRST:
                i_max, j_max, _, _ = new_W.shape
                if rf != i_max*j_max:
                    logger.warning("channels FIRST not processed correctly W_slice.shape {}, rf={} ?".format(new_W.shape, rf))

                for i in range(i_max):
                    for j in range(j_max):                         
                        if num_smooth > 0:
                            logger.debug("Keeping top {} singular values".format(num_smooth))
                            new_W[i,j,:,:] = self.smooth_W(old_W[i,j,:,:], num_smooth, svd_method=params[SVD_METHOD])
                        elif num_smooth < 0:
                            logger.debug("Chomping off top {} singular values".format(-num_smooth))
                            new_W[i,j,:,:] = self.smooth_W_alt(old_W[i,j,:,:], num_smooth, svd_method=params[SVD_METHOD])
                        else:
                            new_W[i,j,:,:] = old_W[i,j,:,:]
                 
            #[N,M,k,k]
            elif channels == CHANNELS.LAST:
                _, _, i_max, j_max = new_W.shape
                if rf != i_max*j_max:
                    logger.warning("channels LAST not processed correctly W_slice.shape {}, rf={} ?".format(new_W.shape, rf))

                for i in range(i_max):
                    for j in range(j_max):   
                        if num_smooth > 0:
                            logger.debug("Keeping top {} singular values".format(num_smooth))
                            new_W[:,:,i,j] = self.smooth_W(old_W[:,:,i,j], num_smooth, svd_method=params[SVD_METHOD])
                        elif num_smooth < 0:
                            logger.debug("Chomping off top {} singular values".format(-num_smooth))
                            new_W[:,:,i,j] = self.smooth_W_alt(old_W[:,:,i,j], num_smooth, svd_method=params[SVD_METHOD])
                        else:
                            new_W[:,:,i,j] = old_W[:,:,i,j]
                        
            else:
                logger.warning("Something went wrong, channels not defined or detected for Conv2D layer, layer {} {} skipped ".format(layer_id, layer_name))
            
            self.replace_layer_weights(layer_id, layer, new_W)
    

        else:
            logger.warning("Something went wrong,UNKNOWN layer {} {} skipped , type={}".format(layer_id, layer_name, layer_type))

        return ww_layer
        

    def SVDSharpness(self, model=None,  pool=True, layers=[], plot=False, start_ids=0):
        """Apply the SVD Sharpness Transform to model
        
        layers:
            List of layer ids. If empty, analyze all layers (default)
            If layer ids < 0, then skip the layers specified
            All layer ids must be > 0 or < 0
        
        pool:
            If False, dot not pool the eigenvalues before analyzing
            Use weightwatcher version 0.2x style iterator, which slices up Conv2D layers in N=rf matrices
            
        """
        
        self.set_model_(model)          
         
        params=DEFAULT_PARAMS.copy()
        params[POOL] = pool
        params[LAYERS] = layers
        params[PLOT] = plot
        params[START_IDS] = start_ids

        if not pool:
            msg = "omly pool=True, (not ww2x) is supported yet for SVDSharpness, ending"
            logger.error(msg)
            raise Exception(msg)
        
        # check framework, return error if framework not supported
        # need to access static method on  Model class

        logger.info("params {}".format(params))
        if not WeightWatcher.valid_params(params):
            msg = "Error, params not valid: \n {}".format(params)
            logger.error(msg)
            raise Exception(msg)
        params = self.normalize_params(params)

     
        #TODO: restrict to ww2x or intra
        layer_iterator = self.make_layer_iterator(model=self.model,  layers=layers, params=params)
            
        for ww_layer in layer_iterator:
            if not ww_layer.skipped and ww_layer.has_weights:
                logger.info("LAYER: {} {}  : {}".format(ww_layer.layer_id, ww_layer.the_type, type(ww_layer.framework_layer)))
                self.apply_svd_sharpness(ww_layer, params)
        
        logger.info("Returning sharpened model")
        return model  
    
    
    
    def apply_svd_sharpness(self, ww_layer, params=None):
        """run permute layer, run power law, identify and remove the spikes"""
        
        if params is None: params = DEFAULT_PARAMS.copy()
        
        self.apply_permute_W(ww_layer, params)
        self.apply_esd(ww_layer, params)
        self.apply_mp_fit(ww_layer, random=False, params=params)

        params['num_smooth'] = - ww_layer.num_spikes
        logger.debug("Detected {} spikes".format(ww_layer.num_spikes))
        
        self.apply_svd_smoothing(ww_layer, params)
        self.apply_unpermute_W(ww_layer, params)

        return ww_layer

    def apply_trap_mp_fit(self, ww_layer, params=None):
        """Run ESD and MP fit in the trap workflow."""
        return remove_traps_ops.apply_trap_mp_fit(self, ww_layer, params=params)

    def identify_remove_trap_mode_indices(self, ww_layer):
        """Backward-compatible wrapper for remove_traps helper mode detection."""
        return remove_traps_ops.identify_trap_mode_indices(self, ww_layer, svals=svals, evals_desc=evals_desc)

    def analyze_single_remove_trap(self, ww_layer, trap_mode_index):
        """Backward-compatible wrapper for remove_traps single-trap artifact extraction."""
        return remove_traps_ops.analyze_single_trap(self, ww_layer, trap_mode_index)

    def _collect_trap_artifacts(self, ww_layer, params=None, seed=None, rng=None):
        """Collect trap artifacts for a single layer using permute + MP/TW workflow."""
        return remove_traps_ops.collect_trap_artifacts(self, ww_layer, params=params, seed=seed, rng=rng)

    def _make_stat_matched_random_matrix(self, T, rng):
        """Build a random matrix with matched shape, mean, and variance."""
        return remove_traps_ops.make_stat_matched_random_matrix(T, rng)

    def apply_remove_traps(self, ww_layer, trap_indices, params=None, seed=None, rng=None):
        """Remove selected traps from one dense WWLayer and replace with matched random matrices."""
        return remove_traps_ops.apply_remove_traps(self, ww_layer, trap_indices, params=params, seed=seed, rng=rng)

    def remove_traps(self, randomized_model=None, layers=[], trap_indices=None, traps=None, seed=None, rng=None, pool=True, plot=True,
                     verify_traps=False, return_analyze=False, start_ids=DEFAULT_START_ID, svd_method=FAST_SVD,
                     base_model=None, peft=DEFAULT_PEFT, trap_state=None, trap_artifacts=None, bulk_ids_by_layer=None, mode_type="trap"):
        """Remove selected randomized MP/TW traps from dense layers."""
        return remove_traps_ops.remove_traps(
            self, randomized_model=randomized_model, layers=layers, trap_indices=trap_indices, traps=traps, seed=seed, rng=rng,
            pool=pool, plot=plot, verify_traps=verify_traps, return_analyze=return_analyze,
            start_ids=start_ids, svd_method=svd_method, base_model=base_model, peft=peft, trap_state=trap_state, trap_artifacts=trap_artifacts,
            bulk_ids_by_layer=bulk_ids_by_layer, mode_type=mode_type
        )

    def remove_modes(self, mode_ids_by_layer, mode_type="trap", randomized_model=None, trap_state=None, **kwargs):
        if mode_type not in ("trap", "bulk"):
            raise ValueError("mode_type must be 'trap' or 'bulk'")
        if mode_type == "trap":
            selections = [(int(layer_id), trap_id)
                          for layer_id, trap_ids in (mode_ids_by_layer or {}).items()
                          for trap_id in trap_ids]
            if not selections:
                raise ValueError("trap_indices must be non-empty when provided")
            traps = pd.DataFrame(selections, columns=["layer_id", "trap_index"])
            return self.remove_traps(randomized_model=randomized_model, traps=traps,
                                     trap_state=trap_state, mode_type="trap", **kwargs)
        return self.remove_traps(randomized_model=randomized_model, trap_state=trap_state, bulk_ids_by_layer=mode_ids_by_layer, mode_type="bulk", **kwargs)


    
    # TODO: put this on the layer itself
    def replace_layer_weights(self, idx, framework_layer, W, B=None):
        """Replace the old layer weights with the new weights in the framework layer"""
    
        framework_layer.replace_layer_weights(W, B=B)
        return


    def analyze_vectors(self, model=None, layers=[], min_evals=DEFAULT_MIN_EVALS, max_evals=DEFAULT_MAX_EVALS,
                        plot=True, savefig=DEF_SAVE_DIR, channels=None, svd_method=FAST_SVD,
                        pl_package=DEFAULT_POWERLAW_PACKAGE, fit_tail=True, vector_entropy_thresholds=None,
                        pl_backend='cpu', *, fix_fingers=False, max_fingers=DEFAULT_MAX_FINGERS,
                        finger_thresh=DEFAULT_FINGER_THRESH, xmax=DEFAULT_XMAX):
        """Return one row per paired singular mode for the selected layers.

        U and V refer to the rows and columns of each matrix in Wmats,
        respectively (after WeightWatcher's framework-specific extraction).
        By default MLE estimates the cutoff between bulk and tail.
        Use pl_package="sharp_mp" for Slope-MP. Both fit_tail=False and
        pl_package=None skip fitting.
        With fit_tail=True the finger and xmax options match analyze().
        Optional absolute entropy thresholds are a mapping with keys 'u'
        and/or 'v'; these are not dimension-calibrated significance tests.
        """
        if isinstance(pl_package, (list, tuple, np.ndarray)):
            raise ValueError("analyze_vectors requires one pl_package. Use analyze() for multiple estimators.")
        if pl_package is None:
            fit_tail = False
        if not fit_tail and (fix_fingers or xmax is not None):
            raise ValueError("Invalid option: fix_fingers and xmax require fit_tail=True.")
        params = DEFAULT_PARAMS.copy()
        params.update({SAVEFIG: savefig, PLOT: plot, MIN_EVALS: min_evals,
                       FIX_FINGERS: fix_fingers, MAX_FINGERS: max_fingers,
                       FINGER_THRESH: finger_thresh, XMAX: xmax,
                       MAX_EVALS: max_evals, CHANNELS_STR: channels, LAYERS: layers,
                       SVD_METHOD: svd_method, PL_PACKAGE: pl_package, PL_BACKEND: pl_backend,
                       'vector_entropy_thresholds': _vector_thresholds(vector_entropy_thresholds)})
        if not WeightWatcher.valid_params(params, raise_on_error=True):
            raise ValueError("Invalid analyze_vectors parameters")
        params = self.normalize_params(params)
        self.set_model_(model)
        frames = []
        for ww_layer in self.make_layer_iterator(model=self.model, layers=layers, params=params):
            if not ww_layer.skipped and ww_layer.has_weights:
                self.apply_normalize_Wmats(ww_layer, params)
                data = self.apply_analyze_eigenvectors(ww_layer, params, fit_tail=fit_tail)
                if not data.empty:
                    frames.append(data)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


    def apply_analyze_eigenvectors(self, ww_layer, params=None, fit_tail=False, prefix=""):
        """Analyze paired left/right singular vectors, retaining legacy summary columns.

        All metrics use the existing unnormalized definitions. The fitted xmin
        splits the paired spectrum into bulk (< xmin) and tail (>= xmin).
        Missing or failed fits leave modes unclassified. Degenerate singular
        subspaces may have nonunique individual vector metrics.
        """
        if params is None:
            params = DEFAULT_PARAMS.copy()
        thresholds = _vector_thresholds(params.get('vector_entropy_thresholds'))

        names = ('vec_entropy', 'loc_ratio', 'part_ratio')
        metrics = (_mode_entropy, localization_ratio, participation_ratio)
        Wmats = ww_layer.Wmats if isinstance(ww_layer.Wmats, list) else [ww_layer.Wmats]
        records = []
        for matrix_id, W in enumerate(Wmats):
            W = np.asarray(W, dtype=np.complex128 if np.iscomplexobj(W) else np.float64)
            if W.ndim != 2:
                raise ValueError("Singular-vector analysis requires two-dimensional weight matrices")
            U, s, Vh = svd_reduced(W, method=params[SVD_METHOD])
            # Match the number of modes in the fitted ESD, including partial spectra.
            n_comp = int(getattr(ww_layer, 'num_components', len(s)))
            for mode in range(min(len(s), n_comp)):
                u, v = U[:, mode], Vh[mode, :].conj()
                record = {'layer_id': ww_layer.layer_id, 'name': ww_layer.name,
                          'longname': getattr(ww_layer, 'longname', ww_layer.name),
                          'matrix_id': matrix_id, 'mode': mode, 'singular_value': float(s[mode]),
                          'eigenvalue': float(s[mode]) ** 2,
                          'u_length': len(u), 'v_length': len(v)}
                for side, vector in (('u', u), ('v', v)):
                    for name, metric in zip(names, metrics):
                        record[f'{side}_{name}'] = float(metric(vector))
                    if side in thresholds:
                        record[f'{side}_high_entropy'] = record[f'{side}_vec_entropy'] > thresholds[side]
                records.append(record)

        data = pd.DataFrame.from_records(records)
        if data.empty:
            return data
        data = data.sort_values('eigenvalue', kind='stable').reset_index(drop=True)
        if fit_tail:
            # The standalone entry point can fit the spectrum without a second SVD.
            ww_layer.evals = data.eigenvalue.to_numpy()
            fit_params = dict(params, **{PLOT: False, SAVEFIG: False})
            self.apply_powerlaw(ww_layer, fit_params)

        xmin = getattr(ww_layer, prefix + 'xmin', None)
        split = (isinstance(xmin, numbers.Real) and np.isfinite(xmin) and xmin > 0
                 and getattr(ww_layer, prefix + 'status', None) != FAILED)
        data['region'] = 'unclassified'
        data['xmin'] = np.nan
        if split:
            # The fit may have used svdvals rather than the factorization.
            # If the spectra agree, classify by matched ranks to keep a mode
            # at xmin in the tail despite solver roundoff.
            evals = data.eigenvalue.to_numpy()
            reference = np.asarray(getattr(ww_layer, 'evals', evals))
            if (reference.shape == evals.shape and
                    np.allclose(np.sort(reference), evals, rtol=1e-4,
                                atol=1e-12 * float(evals[-1]))):
                evals = np.sort(reference)
            data['region'] = np.where(evals < xmin, 'bulk', 'tail')
            data['xmin'] = xmin

        # Overall and split summaries for both sides. Keep the historical
        # bulk_mean_vec_entropy etc. aliases for the smaller Gram side.
        ww_layer.add_column('num_vector_modes', len(data))
        bulk = data.region == 'bulk'
        tail = data.region == 'tail'
        if split:
            ww_layer.add_column('num_bulk_vector_modes', int(bulk.sum()))
            ww_layer.add_column('num_tail_vector_modes', int(tail.sum()))
        for name in names:
            for side in ('u', 'v'):
                values = data[f'{side}_{name}'].to_numpy()
                ww_layer.add_column(f'mean_{side}_{name}', float(values.mean()))
                ww_layer.add_column(f'var_{side}_{name}', float(values.var()))
                if split:
                    for region, mask in (('bulk', bulk), ('tail', tail)):
                        selected = values[mask.to_numpy()]
                        ww_layer.add_column(f'{region}_mean_{side}_{name}',
                                            float(selected.mean()) if len(selected) else np.nan)
                        ww_layer.add_column(f'{region}_var_{side}_{name}',
                                            float(selected.var()) if len(selected) else np.nan)
                    if name == 'vec_entropy':
                        bm, tm = getattr(ww_layer, f'bulk_mean_{side}_{name}'), getattr(ww_layer, f'tail_mean_{side}_{name}')
                        ww_layer.add_column(f'tail_minus_bulk_{side}_{name}', tm - bm)
                        ww_layer.add_column(f'tail_to_bulk_{side}_{name}', tm / bm if bm > 0 else np.nan)
            if split:
                legacy = np.where(data.u_length <= data.v_length,
                                  data[f'u_{name}'], data[f'v_{name}'])
                for region, mask in (('bulk', bulk), ('tail', tail)):
                    selected = legacy[mask.to_numpy()]
                    ww_layer.add_column(f'{region}_mean_{name}',
                                        float(selected.mean()) if len(selected) else np.nan)
                    ww_layer.add_column(f'{region}_var_{name}',
                                        float(selected.var()) if len(selected) else np.nan)

        for side, threshold in thresholds.items():
            ww_layer.add_column(f'{side}_entropy_threshold', threshold)
            regions = [('all', np.ones(len(data), dtype=bool))]
            if split:
                regions += [('bulk', bulk.to_numpy()), ('tail', tail.to_numpy())]
            for region, mask in regions:
                flags = data[f'{side}_high_entropy'].to_numpy()[mask]
                ww_layer.add_column(f'{region}_{side}_high_entropy_count', int(flags.sum()))
                ww_layer.add_column(f'{region}_{side}_high_entropy_pct',
                                    float(100 * flags.mean()) if len(flags) else np.nan)

        if params[PLOT]:
            layer_name = self._append_longname(f"Layer {ww_layer.plot_id}", self._preferred_layer_name(ww_layer))
            titles = ('Vector Entropy', 'Localization Ratio', 'Participation Ratio')
            fig, axs = plt.subplots(4, figsize=(8, 12), sharex=True)
            fig.suptitle(f"Singular Vector Metrics for {layer_name}")
            for ax, name, title in zip(axs[:3], names, titles):
                for side, label in (('u', 'Left (U)'), ('v', 'Right (V)')):
                    ax.scatter(np.arange(len(data)), data[f'{side}_{name}'], marker='.', label=label)
                ax.set_ylabel(title)
                ax.legend()
            axs[3].scatter(np.arange(len(data)), data.eigenvalue, marker='.')
            axs[3].set_ylabel("Eigenvalue")
            axs[3].set_xlabel("Mode rank (ascending eigenvalue)")
            if split:
                for ax in axs:
                    ax.axvline(int(bulk.sum()) - 0.5, color='r', linestyle='--')
            if params.get(SAVEFIG):
                save_fig(plt, "vector_metrics", ww_layer.plot_id, params.get(SAVEDIR))
            plt.show()
            plt.close(fig)

            if split:
                fig, axs = plt.subplots(3, 2, figsize=(10, 9))
                fig.suptitle(f"Singular Vector Bulk/Tail Metrics for {layer_name}")
                for i, (name, title) in enumerate(zip(names, titles)):
                    for j, (side, label) in enumerate((('u', 'Left (U)'), ('v', 'Right (V)'))):
                        ax = axs[i, j]
                        for region, mask, color in (('bulk', bulk, 'blue'), ('tail', tail, 'purple')):
                            selected = data.loc[mask, f'{side}_{name}'].to_numpy()
                            if len(selected):
                                ax.hist(selected, bins=100, color=color, alpha=0.5, label=region, density=True)
                        ax.set_title(f'{label}: {title}')
                        if len(data.loc[bulk | tail]):
                            ax.legend()
                fig.tight_layout()
                if params.get(SAVEFIG):
                    save_fig(plt, "vector_histograms", ww_layer.plot_id, params.get(SAVEDIR))
                plt.show()
                plt.close(fig)
        return data


    # TODO: add
    #   NOT IMPLEMENTED YET BELOW
    # 
    @staticmethod
    def extract_safetensors_config_(weights_dir, model_name, state_dict_filename, start_id = 0):
        # check that filename ends with safetensors
        if not state_dict_filename.endswith(".safetensors"):
            logger.fatal("safetensos file must end with ,safetensors, stopping")
        return WeightWatcher.extract_pytorch_statedict_(weights_dir, model_name, state_dict_filename, start_id = start_id, format=MODEL_FILE_FORMATS.SAFETENSORS, save=False)

    # helper methods for pre-processinf pytorch state_dict files
    @staticmethod
    def extract_pytorch_statedict_(weights_dir, model_name, state_dict_filename, start_id = 0, format=MODEL_FILE_FORMATS.PYTORCH, save=None):
        """Read a pytorch state_dict file, and return a dict of layer configs
        
           Can read model.bin or model.safetensors (detects by filename)
        Parameters:
        
             weights_dir :  ww temp dir with the extracted weights and biases files
             
             model_name: prefix to  the weights files
             
             state_dict_filename: name of the pytorch_model.bin  or safetensors file
             
             start_id: int to start layer id counter
             
             format:  default id MODEL_FILE_FORMATS.PYTORCH, you must set SAFETENSORS to extract it
                          
             save:  (not set by default) save is True for ww_flatfies , False otherwise (use
         
        Returns:
        
            config[layer_id]={name, longname, weightfile, biasfile}
        
        
        Note:  Currently only process dense layers (i.e. transformers), and
               We may not want every layer in the state_dict
               
        Moreover, there is no operational reason to extract safetensors;
             it is only here for testing and may be removed
             that is, to extract the config file
        
        """
        
        config = {}
        
        weight_keys = {}
        if os.path.exists(state_dict_filename):
            logger.debug(f"Reading {state_dict_filename}")
            if format==MODEL_FILE_FORMATS.PYTORCH and state_dict_filename.endswith(".bin"):
                state_dict = torch.load(state_dict_filename, map_location=torch.device('cpu'))
                logger.info(f"Read pytorch state_dict: {state_dict_filename}, len={len(state_dict)}")
                weight_keys = [key for key in state_dict.keys() if 'weight' in key.lower()]
                # we only want the modell but sometimes the state dict has more info
                if 'model' in [str(x) for x in state_dict.keys()]:
                    state_dict = state_dict['model']

            elif format==MODEL_FILE_FORMATS.SAFETENSORS and state_dict_filename.endswith(".safetensors"):

                # since safetensors does not keep the order of the keys we need to
                # read a file with a list keys for the safetensors file
                # 
                #TODO: move this to its own method
                from safetensors import safe_open

                #state_dict = {k: f.get_tensor(k) for k in safe_open(state_dict_filename, framework="pt", device='cpu').keys()}
                state_dict = {}
                with safe_open(state_dict_filename, framework="pt", device='cpu') as f:
                    for k in f.keys():
                        weight_keys[k] = k
        
                logger.info(f"Read safetensors: {state_dict_filename}, len={len(state_dict)}")
         
        else:
            logger.fatal(f"Format: {format } incorrect and /or PyTorch state_dict {state_dict_filename} not found, stopping")
             

            
        
        for layer_id, weight_key in enumerate(weight_keys):
            
            if 'weight' in weight_key or 'bias' in weight_key:
            # TODO: do not save weights by default
                #  and change bias file name depending on safetensors or not
                #
                layer_id_updated = layer_id+start_id  
                name = f"{model_name}.{layer_id_updated}"
                longname = re.sub('.weight$', '', weight_key)
                     
                if format==MODEL_FILE_FORMATS.PYTORCH:   
                    T = state_dict[weight_key]
                elif format==MODEL_FILE_FORMATS.SAFETENSORS:   
                    with safe_open(state_dict_filename, framework="pt", device='cpu') as f:
                        
                        T= f.get_tensor(weight_key)
                
                shape = len(T.shape)  
                #if shape==2:
                W = torch_T_to_np(T)
                
                # TODO: make sure this works with safetensors also
                the_type = WWFlatFile.layer_type_as_str(W)
                    
                # TODO: is this always corret
                has_bias = None
                
                bias_key = re.sub('weight$', 'bias', weight_key)
                if bias_key in state_dict:
                    
                    if format==MODEL_FILE_FORMATS.PYTORCH:   
                        T = state_dict[bias_key]
                    elif format==MODEL_FILE_FORMATS.SAFETENSORS:   
                        with safe_open(state_dict_filename, framework="pt", device='cpu') as f:
                            T= f.get_tensor(bias_key)
                    
                    b = torch_T_to_np(T) 
                    has_bias = True                 
                    
                # TODO: what about Perceptron layers ?
    
                # Save files by default for ww_flatfiles, but only is save=True for safetensores
                if format!=MODEL_FILE_FORMATS.SAFETENSORS or save:
                    weightfile = f"{name}.weight.npy"
                    biasfile = None
    
                    filename = os.path.join(weights_dir,weightfile)
                    logger.debug(f"saving weights to {filename}")
                    np.save(filename, W)
    
                    if has_bias:
                        biasfile = f"{name}.bias.npy"
                        filename = os.path.join(weights_dir,biasfile)
                        logger.debug(f"saving biases to {filename}")
                        np.save(filename, b)
                        
                # safetensors
                elif format==MODEL_FILE_FORMATS.SAFETENSORS:
                    weightfile = state_dict_filename
                    biasfile = None
                    if has_bias:
                        biasfile = state_dict_filename
                        
                else:
                    logger.fatal("Unknown format {format}, stopping")
                    
        
               
                # TODO
                #  add the position id, 0 by default for weights and bias individuallu
                #  allow other, percepton layers, because we need these later
                #  = allow unknown types!
                
                layer_config = {}
                layer_config['key']=weight_key
                layer_config['name']=name
                layer_config['longname']=longname
                layer_config['weightfile']=weightfile
                layer_config['biasfile']=biasfile
                layer_config['type']=the_type
                layer_config['dims']=json.dumps(W.shape)
     
                config[int(layer_id_updated)]=layer_config
                
        return config
    
    
    
    @staticmethod 
    def describe_pytorch_bins(model_dir=None,  **kwargs):
        return WeightWatcher.apply_watcher_to_pytorch_bins(method=METHODS.DESCRIBE, model_dir=model_dir, **kwargs)
    
    @staticmethod 
    def analyze_pytorch_bins(model_dir=None,  **kwargs):
        return WeightWatcher.apply_watcher_to_pytorch_bins(method=METHODS.ANALYZE, model_dir=model_dir, **kwargs)
    
    
    @staticmethod 
    def apply_watcher_to_pytorch_bins(method=describe, model_dir=None, model_name=None, **kwargs):
        """Read the pytorch config and state_dict files, and describe or analyze)
        Notice: the .bin files are parts of oystatedict files, but may or may not contain the ['model'] key
         
        Parameters:  
        
          model_dir:  string, directory of the config file and  pytorch_model.bin file(s)
          
        Returns:
        
          aggregated details dataframe
          
          TODO: maybe intgerate EXTRACT into this
          
          TODO:  this will be depracted soon
        """
        
        total_details = None

        logger.info(f"apply_watcher_to_pytorch_bins files in {model_dir}, returning combined details")    
        if os.path.exists(model_dir) and os.path.isdir(model_dir):
            
            try:                  
                # read config, optional
                if model_name is None:
                    config_filename = os.path.join(model_dir, "config.json")
                    with open(config_filename, "r") as f:
                        model_config = json.loads(f.read())
                            
                    model_name = None
                    if 'model_type' in model_config:
                        model_name = model_config['model_type']
                    if model_name is None:
                         model_name = "UNK"
                    
                logger.info(f"Processing model named: {model_name}")
                
                details = None
                
                # read all pytorch bin files, extract all files, and process
                # note: this is not as smart as it could be but better than using all that memory
                # maybe: need to input the glob, or user has to rename them
                # this has never been tested with more than 1 bin file; maybe not necessary
                start_id = 0
                for state_dict_filename in sorted(glob.glob(f"{model_dir}/pytorch_model*bin")):
                    logger.info(f"loading {state_dict_filename}")
                    model = torch.load(state_dict_filename, map_location=torch.device('cpu'))
                    watcher = WeightWatcher(model=model)
                    
                    # set framework
                    
                    if method == METHODS.DESCRIBE:
                        details = watcher.describe(start_ids = start_id, **kwargs)
                    elif method == METHODS.ANALYZE:
                        details = watcher.analyze(start_ids = start_id, **kwargs) 
                        
                                 
                    if len(details) > 0:
                        details['model_name'] = state_dict_filename
                        details['model_filename'] = state_dict_filename
                       
                        if total_details is None:
                            total_details = details
                        else:
                            #details.layer_id  = details.layer_id + start_id
                            total_details = pd.concat([total_details,details], ignore_index=True)      
                              
                    start_id = total_details.layer_id.max()+1

                    logger.info(f"num layer_ids {len(details)} last layer_id {start_id}")
                
                #https://stackoverflow.com/questions/12309269/how-do-i-write-json-data-to-a-file
               
                        
                
            except Exception as e:
                logger.error(traceback.format_exc())
                logger.fatal(f"Unknown problem, stopping")
            
        else:
            logger.fatal(f"Unknown model_dir {model_dir}, stopping")
            
            
            
        return total_details
    
    #
    # TODO: change names
    #
    # ONLY RUN INTENRALLY:
    #
    @staticmethod 
    def extract_pytorch_bins(model_dir=None, model_name=None, tmp_dir="/tmp", format=None):
        """Read the pytorch config and state_dict files, and create tmp direct, and write W and b .npy files
        
        Used currently to evaluate very large models downloaded from HuggingFace 
        
        Notice: the .bin files are parts of pystatedict files, but may or may not contain the ['model'] key
         
        Can read traditional pytorch_model.bin format and huggingface safe_tensors format

        Parameters:  
        
            model_dir:  string, directory of the config file and  pytorch_model.bin file(s)
            
            model_name:  name of model; if None, method attempts to read config.json in the model_dir
            
            tmp_dir:  root directory for the ww tmp weights_dir  that will contain the flat files
            
            format: 'pytorch' | 'safetensors' | None (will infer format it None)
            
        Returns:   a config which has a name, and layer_configs
        
            config = {
            
                model_name: '...'
                weights_dir: /tmp/...
                layers = {0: layer_config, 1: layer_config, 2:layer_config, ...}
            }
            
        Note: we don't support tf_model.h5 files yet, but this could possible be done in the same way
        The only tf_model.h5 I am currently aware of is for BERT
            
        BE CAREFUL using tmp_dir
        """
        
        weights_dir = tempfile.mkdtemp(dir=tmp_dir, prefix="ww_")
        logger.info(f"extract_pytorch files in {model_dir} and placing them in {weights_dir}")
        
        config = {}
        config['framework'] = FRAMEWORK.PYTORCH
        config['weights_dir'] = weights_dir
        
        # TODO:  infer the format ?
        if format is None:
            format, fileglob = WeightWatcher.infer_model_file_format(model_dir)
            logger.info(f"Inferred format, found: {format}")

        config['format'] = format
        if format==MODEL_FILE_FORMATS.PYTORCH:
            fileglob = f"{model_dir}/pytorch_model*bin"      
        elif format==MODEL_FILE_FORMATS.SAFETENSORS:    
            fileglob = f"{model_dir}/model*safetensors"
        else:
            logger.fatal(f"Unknown file format {format}, quitting")
            

        logger.debug(f"searching for files {fileglob}")
    
        if os.path.exists(model_dir) and os.path.isdir(model_dir):
            
            try:
                         
                # read config, optional
                if model_name is None:
                    config_filename = os.path.join(model_dir, "config.json")
                    with open(config_filename, "r") as f:
                        model_config = json.loads(f.read())
        
                    model_name = model_config['model_type']
                    if model_name is None:
                        model_name = "UNK"
                    
                config['model_name'] = model_name
                logger.info(f"Processing model named: {model_name}")
                
                config['layers'] = {}
                
                
                # read all pytorch bin files, extract all files, and process
                # note: this is not as smart as it could be but better than using all that memory
                # maybe: need to input the glob, or user has to rename them
                # this has never been tested with more than 1 bin file; maybe not necessary
                start_id = 0
                for state_dict_filename in sorted(glob.glob(fileglob)):
                    logger.info(f"reading and extracting {state_dict_filename}")
                    # TODO:  update layer ids
                    layer_configs = WeightWatcher.extract_pytorch_statedict_(weights_dir, model_name, state_dict_filename, start_id, format=format)
                    start_id = np.max([int(x) for x in layer_configs.keys()]) + 1
                    config['layers'].update(layer_configs) 
                    logger.debug(f"next start_id = {start_id}")
                
                #https://stackoverflow.com/questions/12309269/how-do-i-write-json-data-to-a-file
                config_filename   = os.path.join(weights_dir,WW_CONFIG_FILENAME)
                with open(config_filename, 'w', encoding='utf-8') as f:
                    json.dump(config, f, ensure_ascii=False, indent=4)
                        
                
            except Exception as e:
                logger.error(traceback.format_exc())
                logger.fatal(f"Unknown problem, stopping")
            
        else:
            logger.fatal(f"Unknown model_dir {model_dir}, stopping")
            
            
    
    
        return config
       
       
    @staticmethod 
    def write_pystatedict_config(weights_dir,  config):
        """write the config dict to the (tmp) weights dir"""
        
        filename = os.path.join(weights_dir,"ww.config")
        logger.info(f"Writing pystatedict config to {filename} ")
        with open(filename, "w") as f:
            json.dump(config, f)
            
        return filename
    
    @staticmethod 
    def read_pystatedict_config(model_dir):
        """read the pystate config file, ww_config, 
        which has been previously created by running
        
        this method fixes the layer keys to be ints, not strings
        """
        
        # check file is present ?
        filename = os.path.join(model_dir,WW_CONFIG_FILENAME)
        with open(filename, "r") as f:
            config = json.load(f)
            
        # convert keys to strings for comparison
        fixed_config = config
        fixed_config['layers'] = {int(k):v for k,v in config['layers'].items()}
            
            
        return fixed_config
    
    @staticmethod 
    def found_pystate_config(model_dir):
        found = False
        if os.path.isdir(model_dir):
            config_filename = os.path.join(model_dir, 'ww_config')
            found = os.path.isfile(config_filename)
            
        return found
    
    @staticmethod 
    def layer_type_from_str(str_type):
        """convert a string to the layer type enum"""
        
        the_type = LAYER_TYPE.UNKNOWN
        if str_type==NORM:
            the_type = LAYER_TYPE.NORM
        elif str_type==DENSE:
            the_type = LAYER_TYPE.DENSE
        elif str_type==CONV2D:
            the_type = LAYER_TYPE.CONV2D
        elif str_type==CONV1D:
            the_type = LAYER_TYPE.CONV1D
        return the_type


    @staticmethod
    def read_keras_h5_file(model_dir):

        WeightWatcher.load_framework_imports(FRAMEWORK.KERAS)
        
        fileglob = f"{model_dir}/*.h5"
        matching_files = glob.glob(fileglob)
        num_files = len(matching_files)

        if num_files != 1:
            logger.fatal("Sorry, can only read 1 keras h5 file at a time.")
            raise ValueError("Multiple or no Keras H5 files found.")

        model_filename = matching_files[0]  # since num_files must be 1 here
        try:
            logger.debug(f"Reading Keras H5 file {model_filename}")
            loaded_model = tf.keras.models.load_model(model_filename)
            return loaded_model
        except Exception as e:
            logger.fatal(f"Failed to read Keras h5 file {model_filename}. Error: {str(e)}")
            raise  # This will re-raise the caught exception, allowing you to see the full traceback if needed.
        
        

# TODO;
#  get weight and bias .. check how we do it internally

class SafeTensorDict(dict):
    
    """ Stored N safetensors file handles and access them lazily in any order 
    Note: layers are usually named name.weight, name.bias  -- this need to be dealt with"""
    
    import glob
    from safetensors import safe_open
    import logging

    def __init__(self, fileglob, *args, **kwargs):
        super().__init__(*args, **kwargs)  # Initialize the dict
        try:
            self.handles = self.open_safetensor_handles(fileglob)  # Open the handles and store them
            logging.info(f"SafetensorDict initialized with files: {fileglob}")

        except Exception as e:
            logging.error(f"Failed to initialize SafetensorDict with files: {fileglob}")
            raise e
        
        
        for handle in self.handles:
            for key in handle.keys():
                self[key] = None  # Populate with keys, values are lazy-loaded
                
        return
    
    
    @staticmethod
    def open_safetensor_handles(fileglob):
        """Read a list of open files"""
        try:
            logging.info(f"Opening safetensor handles for files: {fileglob}")
            handles = []
            for state_dict_filename in sorted(glob.glob(fileglob)):
                logging.info(f"Opening : {state_dict_filename}")
                f = safe_open(state_dict_filename, framework="pt", device='cpu')
                handles.append(f)
            return handles
        except Exception as e:
            logging.error(f"Failed to open safetensor handles for files: {fileglob}")
            raise e
    
    def close(self):
        """Close all handles and clean up"""
        try:
            self.close_safetensor_handles(self.handles)
            self.handles = []
            self.clear()  # Optionally clear the dictionary
            logging.info("SafetensorDict handles closed and dictionary cleared")
        except Exception as e:
            logging.error("Failed to close SafetensorDict handles")
            raise e
    
    @staticmethod
    def close_safetensor_handles(handles):
        """Close all handles in the list"""
        try:
            for f in handles:
                f.close()
            logging.info("Safetensor handles closed successfully")
        except Exception as e:
            logging.error("Failed to close safetensor handles")
            raise e
    
    def get_value(self, key):
        try:
            value = None
            for f in self.handles:
                if key in f.keys():
                    value = f.get_tensor(key)
                    return value
            if value is None:
                logger.info(f"Key {key} not found in safetensors files, returning []")
                return []
                #raise KeyError(f"Key {key} not found in safetensors files.")
        except Exception as e:
            logging.error(f"Error occurred while getting value for key")
            raise e

    def moe_layers(self, layer_map, start_id):
        """Discover ERGO projections from metadata without loading packed tensors."""
        packed = (".feed_forward.up_proj", ".feed_forward.down_proj")
        dense = (".feed_forward.shared_up_proj", ".feed_forward.shared_down_proj",
                 ".feed_forward.gate_kernel")
        handles = {}
        for handle in self.handles:
            for key in handle.keys():
                if key.endswith(packed + dense):
                    handles.setdefault(key, handle)

        for key in layer_map:
            if key not in handles:
                continue
            tensor_slice = handles[key].get_slice(key)
            shape = tensor_slice.get_shape()
            if key.endswith(packed) and len(shape) == 3:
                for expert_id in range(shape[0]):
                    yield SafeTensorProjection(start_id, key, tensor_slice, shape[1:], expert_id)
                    start_id += 1
            elif key.endswith(dense) and len(shape) == 2:
                yield SafeTensorProjection(start_id, key, tensor_slice, shape)
                start_id += 1
    
    def __getitem__(self, key):
        return self.get_value(key)
    

        
        
    #
    # def extract_deltas(self, model=None,  base_model=None, layers=[]):
    #     """Extracts the deltas (i.e fine-tuning updates) 
    #
    #       Note: for LoRA updates, this could be a problem since we get back a full rank matrix, 
    #       not the low ank update
    #     """
    #
    #     # TODO:  
    #     #   save model weights in what format ?
    #     # since thats the case, we don't really save anything unless we can recover the W rank
    #     layer_iterator = self.make_layer_iterator(model=self.model, layers=layers, params=params, base_model=base_model)    
    #     for ww_layer in  layer_iterator:
    #         print(ww_layer)
        
