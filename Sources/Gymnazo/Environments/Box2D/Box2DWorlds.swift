import Box2D
import Synchronization

/// Creates and destroys Box2D worlds one at a time.
///
/// Box2D keeps every world in one global table and doesn't lock it, so environments on different
/// threads could otherwise claim the same entry. Stepping separate worlds at once is safe.
enum Box2DWorlds {
    private static let table = Mutex(())

    static func create(_ definition: b2WorldDef) -> b2WorldId {
        var definition = definition
        return table.withLock { _ in b2CreateWorld(&definition) }
    }

    /// Destroys a world. Does nothing when it was destroyed before.
    static func destroy(_ world: b2WorldId) {
        table.withLock { _ in
            if b2World_IsValid(world) { b2DestroyWorld(world) }
        }
    }
}
