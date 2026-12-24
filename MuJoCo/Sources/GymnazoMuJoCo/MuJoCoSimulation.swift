import Foundation
import Gymnazo
import mujoco

/// A compiled MuJoCo model. Nothing changes it after loading, so simulations share it freely.
private final class MuJoCoModel: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<mjModel>

    init(xml: URL) throws {
        var message = [CChar](repeating: 0, count: 1_000)
        guard let pointer = mj_loadXML(xml.path, nil, &message, Int32(message.count)) else {
            let reason = message.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw GymnazoError.invalidConfiguration(
                "MuJoCo could not load \(xml.lastPathComponent): \(reason)")
        }
        self.pointer = pointer
    }

    deinit {
        mj_deleteModel(pointer)
    }
}

/// The changing state of one simulation. ``MuJoCoSimulation`` copies it before changing a shared one.
private final class MuJoCoState: @unchecked Sendable {
    let model: MuJoCoModel
    let pointer: UnsafeMutablePointer<mjData>

    init(model: MuJoCoModel) throws {
        guard let pointer = mj_makeData(model.pointer) else {
            throw GymnazoError.operationFailed("MuJoCo could not allocate simulation data.")
        }
        self.model = model
        self.pointer = pointer
    }

    init(copying other: MuJoCoState) {
        guard let pointer = mj_copyData(nil, other.model.pointer, other.pointer) else {
            fatalError("MuJoCo could not allocate simulation data.")
        }
        self.model = other.model
        self.pointer = pointer
    }

    deinit {
        mj_deleteData(pointer)
    }
}

/// A MuJoCo model and its state, with value semantics: a copy moves on independently.
struct MuJoCoSimulation: Sendable {
    private var state: MuJoCoState

    /// Loads a model from an MJCF file and places it in its default state.
    init(xml: URL) throws {
        state = try MuJoCoState(model: MuJoCoModel(xml: xml))
        mj_forward(state.model.pointer, state.pointer)
    }

    /// Joint positions.
    var positions: [Double] {
        Array(UnsafeBufferPointer(start: state.pointer.pointee.qpos, count: positionCount))
    }

    /// Joint velocities.
    var velocities: [Double] {
        Array(UnsafeBufferPointer(start: state.pointer.pointee.qvel, count: velocityCount))
    }

    private var positionCount: Int { Int(state.model.pointer.pointee.nq) }
    private var velocityCount: Int { Int(state.model.pointer.pointee.nv) }

    /// Restarts the simulation from the given joint state.
    mutating func reset(positions: [Double], velocities: [Double]) {
        precondition(positions.count == positionCount && velocities.count == velocityCount)
        makeStateUnique()
        mj_resetData(state.model.pointer, state.pointer)
        state.pointer.pointee.qpos.update(from: positions, count: positions.count)
        state.pointer.pointee.qvel.update(from: velocities, count: velocities.count)
        mj_forward(state.model.pointer, state.pointer)
    }

    /// Holds a control signal for a number of timesteps. MuJoCo clamps it to the model's limits.
    mutating func step(control: [Double], count: Int) {
        precondition(control.count == Int(state.model.pointer.pointee.nu))
        makeStateUnique()
        state.pointer.pointee.ctrl.update(from: control, count: control.count)
        for _ in 0..<count {
            mj_step(state.model.pointer, state.pointer)
        }
        // mj_step leaves the geoms where they were before its last integration.
        mj_kinematics(state.model.pointer, state.pointer)
    }

    private mutating func makeStateUnique() {
        if !isKnownUniquelyReferenced(&state) {
            state = MuJoCoState(copying: state)
        }
    }
}

extension MuJoCoSimulation {
    /// The model's capsules where they are now.
    var scene: MuJoCoScene {
        let model = state.model.pointer.pointee
        let data = state.pointer.pointee
        let capsules = (0..<Int(model.ngeom)).compactMap { geom -> MuJoCoScene.Capsule? in
            guard model.geom_type[geom] == Int32(mjGEOM_CAPSULE.rawValue) else { return nil }
            let size = model.geom_size + 3 * geom
            let color = model.geom_rgba + 4 * geom
            let position = data.geom_xpos + 3 * geom
            let matrix = data.geom_xmat + 9 * geom
            return MuJoCoScene.Capsule(
                radius: Float(size[0]),
                halfLength: Float(size[1]),
                color: SIMD4(color[0], color[1], color[2], color[3]),
                center: SIMD3(Float(position[0]), Float(position[1]), Float(position[2])),
                // The third column of the rotation matrix: the direction of the geom's z axis.
                axis: SIMD3(Float(matrix[2]), Float(matrix[5]), Float(matrix[8]))
            )
        }
        return MuJoCoScene(capsules: capsules)
    }
}
