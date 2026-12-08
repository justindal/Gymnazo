//
// RegistryPrinting.swift
//

import Foundation

extension Gymnazo {
    /// Formats the registered environment ids as a grouped table, like Gymnasium's
    /// `pprint_registry`.
    ///
    /// Ids with a namespace (`MyGame/Maze-v0`) are grouped under the namespace. Other
    /// ids are grouped under their ``EnvCategory``, or "Other" when they have none.
    ///
    /// ```swift
    /// print(await Gymnazo.formattedRegistry())
    /// // ===== Classic Control =====
    /// // Acrobot                 Acrobot-v1              CartPole
    /// // ...
    /// ```
    ///
    /// - Parameters:
    ///   - columns: Number of ids per row.
    ///   - excludeGroups: Group names (namespaces or category names) to leave out.
    ///   - registry: The registry to format.
    /// - Returns: The formatted table.
    public static func formattedRegistry(
        columns: Int = 3,
        excludeGroups: Set<String> = [],
        registry: GymnazoRegistry = .shared
    ) async -> String {
        formatRegistry(await registry.envSpecs(), columns: columns, excludeGroups: excludeGroups)
    }

    /// Prints the registered environment ids as a grouped table, like Gymnasium's
    /// `pprint_registry`. See ``formattedRegistry(columns:excludeGroups:registry:)``.
    ///
    /// - Parameters:
    ///   - columns: Number of ids per row.
    ///   - excludeGroups: Group names (namespaces or category names) to leave out.
    ///   - registry: The registry to print.
    public static func printRegistry(
        columns: Int = 3,
        excludeGroups: Set<String> = [],
        registry: GymnazoRegistry = .shared
    ) async {
        print(await formattedRegistry(columns: columns, excludeGroups: excludeGroups, registry: registry))
    }

    static func formatRegistry(
        _ specs: [String: EnvSpec],
        columns: Int,
        excludeGroups: Set<String>
    ) -> String {
        let columns = max(1, columns)
        var groups: [String: [String]] = [:]
        for spec in specs.values {
            let group = spec.namespace ?? spec.category?.rawValue ?? EnvCategory.other.rawValue
            guard !excludeGroups.contains(group) else { continue }
            groups[group, default: []].append(spec.id)
        }
        guard !groups.isEmpty else { return "" }

        let width = (groups.values.flatMap { $0 }.map(\.count).max() ?? 0) + 2
        var sections: [String] = []
        for group in orderedGroups(groups.keys) {
            let ids = groups[group]!.sorted()
            var lines = ["===== \(group) ====="]
            for start in stride(from: 0, to: ids.count, by: columns) {
                let row = ids[start..<min(start + columns, ids.count)]
                let line = row.enumerated().map { index, id in
                    index == row.count - 1 ? id : id.padding(toLength: width, withPad: " ", startingAt: 0)
                }.joined()
                lines.append(line)
            }
            sections.append(lines.joined(separator: "\n"))
        }
        return sections.joined(separator: "\n\n")
    }

    /// Bundled categories in their declared order, then namespaces alphabetically.
    private static func orderedGroups(_ names: some Sequence<String>) -> [String] {
        let categoryOrder = EnvCategory.allCases.map(\.rawValue)
        return names.sorted { lhs, rhs in
            let left = categoryOrder.firstIndex(of: lhs) ?? categoryOrder.count
            let right = categoryOrder.firstIndex(of: rhs) ?? categoryOrder.count
            return left == right ? lhs < rhs : left < right
        }
    }
}
