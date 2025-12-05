import tritonclient.http as httpclient
import numpy as np

def test_simple_add():
    try:
        # Create client
        triton_client = httpclient.InferenceServerClient(url="localhost:8000")
        model_name = "simple_add"

        # Check server health
        if not triton_client.is_server_live():
            print("Server is not live")
            return
        if not triton_client.is_server_ready():
            print("Server is not ready")
            return
        if not triton_client.is_model_ready(model_name):
            print(f"Model {model_name} is not ready")
            return

        # Prepare inputs
        input0_data = np.array([0, 1, 2, 3], dtype=np.int32)
        input1_data = np.array([10, 10, 10, 10], dtype=np.int32)

        inputs = []
        inputs.append(httpclient.InferInput("INPUT0", input0_data.shape, "INT32"))
        inputs.append(httpclient.InferInput("INPUT1", input1_data.shape, "INT32"))

        # Initialize the data
        inputs[0].set_data_from_numpy(input0_data)
        inputs[1].set_data_from_numpy(input1_data)

        # Prepare outputs
        outputs = []
        outputs.append(httpclient.InferRequestedOutput("OUTPUT0"))

        # Send request
        print(f"Sending request to {model_name}...")
        results = triton_client.infer(model_name=model_name, inputs=inputs, outputs=outputs)

        # Get response
        output0_data = results.as_numpy("OUTPUT0")
        
        print("\nInference Results:")
        for i in range(len(input0_data)):
            print(f"{input0_data[i]} + {input1_data[i]} = {output0_data[i]}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_simple_add()
