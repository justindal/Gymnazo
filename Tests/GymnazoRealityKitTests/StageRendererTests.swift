import Gymnazo
import MetalKit
import Testing

@testable import GymnazoRealityKit

@Suite("3D view drawing", .serialized)
@MainActor
struct StageRendererTests {
    @Test
    func drawsOnlyWhenTheSnapshotChanges() throws {
        var env = try MetroRunner()
        defer { env.close() }
        _ = try env.reset(seed: 7)
        let view = MTKView(
            frame: CGRect(x: 0, y: 0, width: 90, height: 60), device: MTLCreateSystemDefaultDevice()
        )
        let renderer = StageRenderer<MetroRunnerStage>()
        renderer.attach(to: view)
        #expect(view.isPaused)

        for _ in 0..<2 {
            renderer.show(env.currentSnapshot, in: view)
            #expect(!view.isPaused)
            renderer.draw(in: view)
            #expect(!view.isPaused)
            renderer.draw(in: view)
            #expect(view.isPaused)
        }

        renderer.mtkView(view, drawableSizeWillChange: CGSize(width: 180, height: 120))
        #expect(!view.isPaused)
    }
}
