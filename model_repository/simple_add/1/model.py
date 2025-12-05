import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def initialize(self, args):
        """
        Called when the model is being loaded.
        """
        print("Initialized simple_add model")
        self.model_config = args

    def execute(self, requests):
        """
        Called when a request is received.
        """
        responses = []
        for request in requests:
            # Get inputs
            in_0 = pb_utils.get_input_tensor_by_name(request, "INPUT0")
            in_1 = pb_utils.get_input_tensor_by_name(request, "INPUT1")

            # Perform addition
            out_0 = in_0.as_numpy() + in_1.as_numpy()

            # Create output tensor
            out_tensor_0 = pb_utils.Tensor("OUTPUT0", out_0.astype(np.int32))

            # Create response
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor_0]))
        
        return responses

    def finalize(self):
        """
        Called when the model is being unloaded.
        """
        print("Finalized simple_add model")
