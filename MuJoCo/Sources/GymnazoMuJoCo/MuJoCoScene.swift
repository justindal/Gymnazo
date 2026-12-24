/// What to draw for one frame of a MuJoCo environment, in meters with z up.
///
/// ``InvertedPendulum/render()`` returns it as `RenderOutput.other(_:)` in the `human` render
/// mode. Show it with ``MuJoCoView``.
public struct MuJoCoScene: Sendable, Equatable {
    /// A cylinder with a half sphere on each end.
    public struct Capsule: Sendable, Equatable {
        /// The radius of the cylinder and its ends.
        public let radius: Float
        /// Half the length of the cylinder, without its ends.
        public let halfLength: Float
        /// Red, green, blue and alpha, from `0` to `1`.
        public let color: SIMD4<Float>
        /// The capsule's middle.
        public let center: SIMD3<Float>
        /// The unit vector the capsule points along.
        public let axis: SIMD3<Float>
    }

    /// The capsules in the scene, always in the same order for one environment.
    public let capsules: [Capsule]
}
