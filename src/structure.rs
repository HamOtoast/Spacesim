//! Structural loads without wobble.
//!
//! KSP joins parts with springy physics joints, which causes wobbly rockets,
//! "autostrut" hacks, and Kraken explosions from stiff-spring instability. Here
//! the vessel moves as one rigid body, and we compute — exactly, in closed form —
//! the force and torque each joint must transmit to make every part follow that
//! rigid motion. If a joint's load exceeds its strength, it breaks and the
//! vessel splits. Same gameplay (bad designs fail under load), none of the jank.

use crate::math::DVec3;

/// Input describing one part for the load solver. All vectors in vessel axes.
#[derive(Clone, Copy, Debug)]
pub struct StructNode {
    /// Parent part index. Parents must come before children (index order).
    pub parent: Option<usize>,
    pub mass: f64,
    /// Part centre of mass (vessel coordinates).
    pub position: DVec3,
    /// Joint location connecting this part to its parent.
    pub attach_point: DVec3,
    /// Non-gravitational external force acting on this part (thrust, drag, contact).
    pub external_force: DVec3,
    pub max_force: f64,
    pub max_torque: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JointLoad {
    /// Force exerted by the parent on this part's subtree (vessel axes).
    pub force: DVec3,
    /// Torque about the joint point exerted by the parent on the subtree.
    pub torque: DVec3,
    /// max(|F|/F_max, |τ|/τ_max); > 1 means the joint fails.
    pub utilization: f64,
}

/// Compute loads on every joint. Index `i` of the result is the joint between
/// part `i` and its parent (the root's entry is zero).
///
/// * `com`   – vessel centre of mass (vessel coords)
/// * `accel` – acceleration of the COM *minus gravity* (proper acceleration), vessel axes.
///   Uniform gravity accelerates every part equally and produces no internal load.
/// * `omega`, `alpha` – angular velocity / acceleration, vessel axes.
pub fn joint_loads(nodes: &[StructNode], com: DVec3, accel: DVec3, omega: DVec3, alpha: DVec3) -> Vec<JointLoad> {
    let n = nodes.len();
    // S_i: total force subtree i needs from its parent joint.
    // M_i: first moment Σ r_j × f_j about the vessel origin.
    let mut s = vec![DVec3::ZERO; n];
    let mut m = vec![DVec3::ZERO; n];
    for (j, node) in nodes.iter().enumerate() {
        let r = node.position - com;
        let a_j = accel + alpha.cross(r) + omega.cross(omega.cross(r));
        let f_j = a_j * node.mass - node.external_force;
        s[j] = f_j;
        m[j] = node.position.cross(f_j);
    }
    for i in (0..n).rev() {
        if let Some(p) = nodes[i].parent {
            debug_assert!(p < i, "parents must precede children");
            let (si, mi) = (s[i], m[i]);
            s[p] += si;
            m[p] += mi;
        }
    }
    nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            if node.parent.is_none() {
                return JointLoad::default();
            }
            let force = s[i];
            let torque = m[i] - node.attach_point.cross(force);
            let utilization = (force.length() / node.max_force).max(torque.length() / node.max_torque);
            JointLoad { force, torque, utilization }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3-part stack under 2 g of thrust from the bottom part.
    #[test]
    fn stack_under_thrust() {
        // y-up stack: engine (0) at y=0 is root, tank (1) at y=2, capsule (2) at y=4
        let mk = |parent, mass, y: f64, f: f64| StructNode {
            parent,
            mass,
            position: DVec3::new(0.0, y, 0.0),
            attach_point: DVec3::new(0.0, y - 1.0, 0.0),
            external_force: DVec3::new(0.0, f, 0.0),
            max_force: 1e9,
            max_torque: 1e9,
        };
        let total = 1000.0 + 3000.0 + 500.0;
        let a = 20.0;
        let nodes = [mk(None, 1000.0, 0.0, total * a), mk(Some(0), 3000.0, 2.0, 0.0), mk(Some(1), 500.0, 4.0, 0.0)];
        let com = DVec3::new(0.0, (3000.0 * 2.0 + 500.0 * 4.0) / total, 0.0);
        let loads = joint_loads(&nodes, com, DVec3::new(0.0, a, 0.0), DVec3::ZERO, DVec3::ZERO);
        // joint below capsule pushes it with m_capsule * a; below tank with (tank+capsule) * a
        assert!((loads[2].force.y - 500.0 * a).abs() < 1e-9);
        assert!((loads[1].force.y - 3500.0 * a).abs() < 1e-9);
        assert!(loads[1].torque.length() < 1e-9);
    }

    #[test]
    fn spinning_part_is_held_by_centripetal_force() {
        let nodes = [
            StructNode { parent: None, mass: 100.0, position: DVec3::ZERO, attach_point: DVec3::ZERO, external_force: DVec3::ZERO, max_force: 1.0, max_torque: 1.0 },
            StructNode { parent: Some(0), mass: 1.0, position: DVec3::new(10.0, 0.0, 0.0), attach_point: DVec3::new(10.0, 0.0, 0.0), external_force: DVec3::ZERO, max_force: 50.0, max_torque: 1e9 },
        ];
        let com = DVec3::new(10.0 / 101.0, 0.0, 0.0);
        let w = 3.0; // rad/s
        let loads = joint_loads(&nodes, com, DVec3::ZERO, DVec3::new(0.0, 0.0, w), DVec3::ZERO);
        let r = 10.0 - com.x;
        assert!((loads[1].force.x + w * w * r).abs() < 1e-9);
        assert!(loads[1].utilization > 1.0); // 89 N > 50 N: it rips off
    }
}
