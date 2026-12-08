import MLX
import Testing

@testable import Gymnazo

@Suite("Graph spaces with Dict and Tuple features")
struct GraphCompositeSpaceTests {
    private func makeSpace() -> Graph<Dict, Tuple> {
        Graph(
            nodeSpace: Dict([
                "kind": Discrete(n: 3),
                "position": Box(low: -1, high: 1, shape: [2]),
            ]),
            edgeSpace: Tuple(Discrete(n: 2, start: 1), MultiBinary(n: 2)),
            maxNodes: 4,
            maxEdges: 5
        )
    }

    @Test
    func samplesBelongToTheSpace() {
        let space = makeSpace()
        for seed in 0..<10 {
            let graph = space.sampleGraph(key: MLX.key(UInt64(seed)), mask: nil, probability: nil)
            #expect(graph.nodes.shape == [4, 3])
            #expect(graph.edges.shape == [5, 3])
            #expect(space.containsGraph(graph))
            #expect(space.contains(space.sample(key: MLX.key(UInt64(seed)))))
        }
    }

    @Test
    func rejectsInvalidCompositeNode() {
        let space = makeSpace()
        let graph = space.sampleGraph(key: MLX.key(1), mask: nil, probability: nil)
        var nodes = graph.nodes
        nodes[0] = MLXArray([5, 0, 0] as [Float])
        let broken = GraphSample(
            nodes: nodes, edges: graph.edges, edgeLinks: graph.edgeLinks,
            nodeMask: graph.nodeMask, edgeMask: graph.edgeMask)
        #expect(!space.containsGraph(broken))
    }

    @Test
    func flattensCompositeFeaturesAndRoundTrips() throws {
        let space = makeSpace()
        let flatSpace = try #require(try flatten_space(space) as? Graph<Box, Box>)
        #expect(flatSpace.nodeSpace.shape == [5])
        #expect(flatSpace.edgeSpace.shape == [4])

        let graph = space.sampleGraph(key: MLX.key(3), mask: nil, probability: nil)
        let flat = try #require(try flatten(space: space, sample: graph) as? GraphSample)
        #expect(flat.nodes.shape == [4, 5])
        #expect(flat.edges.shape == [5, 4])
        let restored = try #require(try unflatten(space: space, flattened: flat) as? GraphSample)
        #expect(MLX.allClose(restored.nodes, graph.nodes).item(Bool.self))
        #expect(MLX.allClose(restored.edges, graph.edges).item(Bool.self))
    }

    @Test
    func discreteNodeSpaceIsSupported() throws {
        let space = Graph(
            nodeSpace: Discrete(n: 4), edgeSpace: Box(low: 0, high: 1, shape: [1]),
            maxNodes: 3, maxEdges: 2)
        let graph = space.sampleGraph(key: MLX.key(9), mask: nil, probability: nil)
        #expect(graph.nodes.shape == [3, 1])
        #expect(space.containsGraph(graph))
        let flat = try #require(try flatten(space: space, sample: graph) as? GraphSample)
        #expect(flat.nodes.shape == [3, 4])
    }

    @Test
    func typedGraphHoldsDictionaryNodesAndTupleEdges() throws {
        let nodeSpace = DictionaryValueSpace([
            "kind": AnyValueSpace(try DiscreteValueSpace(n: 3)),
            "position": AnyValueSpace(try BoxValueSpace(low: -1, high: 1, shape: [2])),
        ])
        let edgeSpace = TupleValueSpace([
            AnyValueSpace(try DiscreteValueSpace(n: 2)),
            AnyValueSpace(try MultiBinaryValueSpace(n: 2)),
        ])
        let space = try GraphValueSpace(
            nodeSpace: nodeSpace, edgeSpace: edgeSpace, maxNodes: 4, maxEdges: 5)
        var generator = SeededGenerator(seed: 11)
        for _ in 0..<10 {
            let graph = try space.sample(using: &generator)
            #expect(space.containsValue(graph))
            let erased = space.encodeValue(graph)
            #expect(AnyValueSpace(space).containsValue(erased))
            let flat = try space.flattenValue(graph)
            let restored = try space.unflattenValue(flat)
            #expect(space.encodeValue(restored) == erased)
        }
    }
}
