import MLX
import MLXNN

/// Runs `body` with random numbers that follow from `key`, or with MLX's own when it is `nil`.
///
/// A custom features extractor sets its own weights while it is created, so this makes them the
/// same for the same seed.
func withInitializationKey<R>(_ key: MLXArray?, _ body: () throws -> R) throws -> R {
    guard let key else { return try body() }
    let seed = key.asArray(UInt32.self).reduce(UInt64(0)) { ($0 << 32) | UInt64($1) }
    // The other layers use the plain key, so this keeps the two sequences apart.
    let state = MLXRandom.RandomState(seed: seed ^ 0x9E37_79B9_7F4A_7C15)
    return try withRandomState(state) { try body() }
}

/// Draws new weights for the linear and convolution layers in `module` from `key`.
///
/// Custom features extractors keep the weights that they were created with.
func initializeModuleWeights(_ module: Module, key: inout MLXArray) throws {
    guard !isCustomFeaturesExtractor(module) else { return }
    if let linear = module as? Linear {
        let (weightKey, nextKey) = MLX.split(key: key, stream: .cpu)
        key = nextKey
        let scale = Float(1.0 / Float(linear.weight.shape[1])).squareRoot()
        var parameters: [String: MLXArray] = [
            "weight": MLX.uniform(-scale..<scale, linear.weight.shape, key: weightKey)
        ]
        if linear.bias != nil {
            let (biasKey, nextKey) = MLX.split(key: key, stream: .cpu)
            key = nextKey
            parameters["bias"] = MLX.uniform(-scale..<scale, [linear.weight.shape[0]], key: biasKey)
        }
        try linear.update(parameters: ModuleParameters.unflattened(parameters), verify: .none)
    } else if let convolution = module as? Conv1d {
        try initializeConvolutionWeights(convolution, key: &key)
    } else if let convolution = module as? Conv2d {
        try initializeConvolutionWeights(convolution, key: &key)
    } else if let convolution = module as? Conv3d {
        try initializeConvolutionWeights(convolution, key: &key)
    }

    let children = module.children()
    for name in children.keys.sorted() {
        guard let child = children[name] else { continue }
        try initializeModuleWeights(child: child, key: &key)
    }
}

private func initializeConvolutionWeights(_ convolution: Module, key: inout MLXArray) throws {
    let weight: MLXArray
    let bias: MLXArray?
    let groups: Int
    switch convolution {
    case let convolution as Conv1d:
        weight = convolution.weight
        bias = convolution.bias
        groups = convolution.groups
    case let convolution as Conv2d:
        weight = convolution.weight
        bias = convolution.bias
        groups = convolution.groups
    case let convolution as Conv3d:
        weight = convolution.weight
        bias = convolution.bias
        groups = convolution.groups
    default:
        return
    }

    let (weightKey, nextKey) = MLX.split(key: key, stream: .cpu)
    key = nextKey
    let fanIn = weight.shape.dropFirst().reduce(groups, *)
    let scale = Float(1.0 / Float(fanIn)).squareRoot()
    var parameters: [String: MLXArray] = [
        "weight": MLX.uniform(-scale..<scale, weight.shape, key: weightKey)
    ]
    if bias != nil {
        parameters["bias"] = MLX.zeros([weight.shape[0]])
    }
    try convolution.update(parameters: ModuleParameters.unflattened(parameters), verify: .none)
}

private func initializeModuleWeights(child: NestedItem<String, Module>, key: inout MLXArray) throws
{
    switch child {
    case .none:
        return
    case .value(let module):
        try initializeModuleWeights(module, key: &key)
    case .array(let modules):
        for module in modules {
            try initializeModuleWeights(child: module, key: &key)
        }
    case .dictionary(let modules):
        for name in modules.keys.sorted() {
            guard let module = modules[name] else { continue }
            try initializeModuleWeights(child: module, key: &key)
        }
    }
}
