import MLX
import MLXNN

/// Builds multi-layer perceptrons.
public enum MLPFactory {
    /// Creates a multi-layer perceptron (MLP), a
    /// collection of fully connected layers each followed
    /// by an activation function.
    ///
    /// - Parameters:
    ///   - inputDim: Dimension of the input vector.
    ///   - outputDim: Dimension of the output vector.
    ///   - hiddenLayers: The hidden layers of the network.
    ///   - activation: The activation function to use for each layer.
    ///   - squashOutput: Whether to squash the output using a Tanh activation function.
    ///   - withBias: Whether the linear layers learn an additive bias.
    ///   - preLinear: Creates a layer to add before each linear layer, given its input size.
    ///   - postLinear: Creates a layer to add after each linear layer, given its output size.
    public static func make(
        inputDim: Int,
        outputDim: Int,
        hiddenLayers: [Int],
        activation: () -> any UnaryLayer = { ReLU() },
        withBias: Bool = true,
        squashOutput: Bool = false,
        preLinear: ((Int) -> any UnaryLayer)? = nil,
        postLinear: ((Int) -> any UnaryLayer)? = nil
    ) -> Sequential {
        var layers: [any UnaryLayer] = []
        var currentDim = inputDim

        for hidden in hiddenLayers {
            if let pre = preLinear {
                layers.append(pre(currentDim))
            }

            layers.append(Linear(currentDim, hidden, bias: withBias))

            if let post = postLinear {
                layers.append(post(hidden))
            }

            layers.append(activation())
            currentDim = hidden
        }

        if outputDim > 0 {
            if let pre = preLinear {
                layers.append(pre(currentDim))
            }

            layers.append(Linear(currentDim, outputDim, bias: withBias))

            if squashOutput {
                layers.append(Tanh())
            }
        }
        return Sequential(layers: layers)
    }
}
