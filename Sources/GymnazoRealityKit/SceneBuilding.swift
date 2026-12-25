import CoreGraphics
import Foundation
import RealityKit

/// An sRGB color with channels from 0 to 255.
struct SceneColor: Hashable {
    var red: Float
    var green: Float
    var blue: Float

    init(_ red: Float, _ green: Float, _ blue: Float) {
        self.red = min(red, 255)
        self.green = min(green, 255)
        self.blue = min(blue, 255)
    }

    private var platformColor: SimpleMaterial.Color {
        .init(
            red: CGFloat(red) / 255,
            green: CGFloat(green) / 255,
            blue: CGFloat(blue) / 255,
            alpha: 1
        )
    }

    func material(roughness: Float = 0.7, isMetallic: Bool = false) -> SimpleMaterial {
        SimpleMaterial(
            color: platformColor,
            roughness: .float(roughness),
            isMetallic: isMetallic
        )
    }

    var unlitMaterial: UnlitMaterial {
        UnlitMaterial(color: platformColor)
    }
}

extension Entity {
    /// Adds a box between two corners.
    @discardableResult
    func addBox(
        from low: SIMD3<Float>,
        to high: SIMD3<Float>,
        cornerRadius: Float = 0,
        _ color: SceneColor
    ) -> ModelEntity {
        addModel(
            .generateBox(size: high - low, cornerRadius: cornerRadius),
            color,
            at: (low + high) / 2
        )
    }

    @discardableResult
    func addModel(
        _ mesh: MeshResource,
        _ color: SceneColor,
        at position: SIMD3<Float> = .zero
    ) -> ModelEntity {
        let model = ModelEntity(mesh: mesh, materials: [color.material()])
        model.position = position
        addChild(model)
        return model
    }

    /// Adds a sky that surrounds the camera.
    func addSky(_ color: SceneColor, radius: Float) {
        var material = color.unlitMaterial
        material.faceCulling = .front
        addChild(ModelEntity(mesh: .generateSphere(radius: radius), materials: [material]))
    }

    /// Adds a sun that casts shadows.
    func addSun(from sun: SIMD3<Float>, shadowDistance: Float) {
        let light = DirectionalLight()
        light.light.intensity = 3_000
        light.shadow = .init(
            shadowProjection: .automatic(maximumDistance: shadowDistance),
            depthBias: 2
        )
        light.look(at: .zero, from: sun, relativeTo: nil)
        addChild(light)
    }
}

extension EnvironmentResource {
    /// Light from a plain bright sky above a darker ground.
    static let outdoors: EnvironmentResource? = {
        let (width, height) = (64, 32)
        let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )
        guard let context else { return nil }
        context.setFillColor(red: 0.62, green: 0.66, blue: 0.7, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setFillColor(red: 0.42, green: 0.42, blue: 0.4, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height / 2))
        return context.makeImage().flatMap { try? EnvironmentResource(equirectangular: $0) }
    }()
}

extension MeshResource {
    /// Convex polygons facing up the z axis, or prisms of the given height standing on them.
    @MainActor
    static func polygons(_ polygons: [[SIMD3<Float>]], height: Float = 0) -> MeshResource? {
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var indices: [UInt32] = []

        func addFace(_ corners: [SIMD3<Float>], normal: SIMD3<Float>) {
            let first = UInt32(positions.count)
            positions += corners
            normals += corners.map { _ in normal }
            for corner in 1..<UInt32(corners.count - 1) {
                indices += [first, first + corner, first + corner + 1]
            }
        }

        let up = SIMD3<Float>(0, 0, 1)
        for polygon in polygons where polygon.count > 2 {
            let base = isCounterclockwise(polygon) ? polygon : polygon.reversed()
            addFace(base.map { $0 + up * height }, normal: up)
            guard height > 0 else { continue }
            addFace(base.reversed(), normal: -up)
            for (start, end) in zip(base, base.dropFirst() + base.prefix(1)) where start != end {
                addFace(
                    [start, end, end + up * height, start + up * height],
                    normal: simd_normalize(simd_cross(end - start, up))
                )
            }
        }
        guard !positions.isEmpty else { return nil }

        var descriptor = MeshDescriptor(name: "polygons")
        descriptor.positions = MeshBuffer(positions)
        descriptor.normals = MeshBuffer(normals)
        descriptor.primitives = .triangles(indices)
        return try? .generate(from: [descriptor])
    }

    private static func isCounterclockwise(_ polygon: [SIMD3<Float>]) -> Bool {
        var area: Float = 0
        for (start, end) in zip(polygon, polygon.dropFirst() + polygon.prefix(1)) {
            area += start.x * end.y - end.x * start.y
        }
        return area >= 0
    }
}
