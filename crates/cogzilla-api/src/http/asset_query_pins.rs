//! What `parse_query` makes of `assets`, `asset_bidx` and `asset_as_band`, input by input.
//! The table pins the answers the `/stac` routes have always been given, so the code that
//! reads these parameters can be rearranged without any of them moving.

use crate::http::query::parse_query;

/// The fields of the parsed query that the asset parameters fill, written on one line.
fn seen(query: &str) -> String {
    let pq = parse_query(Some(query));
    let errors: Vec<&str> = pq.errors.iter().map(|e| e.message.as_str()).collect();
    format!(
        "assets={:?} bidx={:?} exprs={:?} as_band={} top_bidx={:?} errors={:?}",
        pq.assets, pq.asset_bidx, pq.asset_exprs, pq.asset_as_band, pq.bidx, errors
    )
}

struct Pin {
    q: &'static str,
    a: &'static str,
    b: &'static str,
    e: &'static str,
    ab: bool,
    tb: &'static str,
    err: &'static str,
}

const D: Pin = Pin {
    q: "",
    a: "",
    b: "",
    e: "",
    ab: false,
    tb: "",
    err: "",
};

impl Pin {
    fn expected(&self) -> String {
        let err = self
            .err
            .replace("$B", "expected positive integer band indices in |bidx=")
            .replace("$A", "expected positive integer band indices in asset_bidx")
            .replace("$F", "expected asset_bidx=name|1,2,3");
        format!(
            "assets=[{}] bidx=[{}] exprs=[{}] as_band={} top_bidx=[{}] errors=[{err}]",
            self.a, self.b, self.e, self.ab, self.tb
        )
    }
}

/// A query and what is seen of it.
const PINS: &[Pin] = &[
    // Plain names.
    Pin {
        q: "assets=red",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red&assets=nir",
        a: r#""red", "nir""#,
        ..D
    },
    Pin {
        q: "assets=red,nir",
        a: r#""red", "nir""#,
        ..D
    },
    Pin {
        q: "assets=red,nir&assets=blue",
        a: r#""red", "nir", "blue""#,
        ..D
    },
    Pin {
        q: "assets=red,,nir,",
        a: r#""red", "nir""#,
        ..D
    },
    Pin { q: "assets=", ..D },
    Pin { q: "assets=,", ..D },
    Pin { q: "assets", ..D },
    Pin {
        q: "assets=red&assets=red",
        a: r#""red", "red""#,
        ..D
    },
    Pin {
        q: "assets=red,red",
        a: r#""red", "red""#,
        ..D
    },
    Pin {
        q: "assets=%20red%20",
        a: r#"" red ""#,
        ..D
    },
    Pin {
        q: "assets=red,%20nir",
        a: r#""red", " nir""#,
        ..D
    },
    Pin {
        q: "assets=my+asset",
        a: r#""my+asset""#,
        ..D
    },
    Pin {
        q: "assets=my%20asset",
        a: r#""my asset""#,
        ..D
    },
    Pin {
        q: "assets=my%2Basset",
        a: r#""my+asset""#,
        ..D
    },
    Pin {
        q: "assets=B04&assets=b04",
        a: r#""B04", "b04""#,
        ..D
    },
    Pin {
        q: "assets=r%C3%A9d",
        a: r#""réd""#,
        ..D
    },
    Pin {
        q: "assets=red%2Cnir",
        a: r#""red", "nir""#,
        ..D
    },
    Pin {
        q: "assets=red=1",
        a: r#""red=1""#,
        ..D
    },
    // Band indexes after a pipe.
    Pin {
        q: "assets=visual|bidx=1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=3,2,1",
        a: r#""visual""#,
        b: r#"("visual", [3, 2, 1])"#,
        ..D
    },
    Pin {
        q: "assets=visual%7Cbidx%3D3,2,1",
        a: r#""visual""#,
        b: r#"("visual", [3, 2, 1])"#,
        ..D
    },
    Pin {
        q: "assets=visual%7Cbidx%3D3%2C2%2C1",
        a: r#""visual""#,
        b: r#"("visual", [3, 2, 1])"#,
        ..D
    },
    Pin {
        q: "assets=visual%7cbidx=1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|indexes=1,2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1|indexes=2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|indexes=2|bidx=1",
        a: r#""visual""#,
        b: r#"("visual", [2, 1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1|bidx=2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1,1",
        a: r#""visual""#,
        b: r#"("visual", [1, 1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1&assets=visual|bidx=2",
        a: r#""visual", "visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1&assets=red|bidx=1",
        a: r#""visual", "red""#,
        b: r#"("visual", [1]), ("red", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=3,1&assets=red",
        a: r#""visual", "red""#,
        b: r#"("visual", [3, 1])"#,
        ..D
    },
    Pin {
        q: "assets=red&assets=visual|bidx=3,1",
        a: r#""red", "visual""#,
        b: r#"("visual", [3, 1])"#,
        ..D
    },
    Pin {
        q: "assets=visual&assets=visual|bidx=2",
        a: r#""visual", "visual""#,
        b: r#"("visual", [2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=2&assets=visual",
        a: r#""visual", "visual""#,
        b: r#"("visual", [2])"#,
        ..D
    },
    Pin {
        q: "assets=visual,red|bidx=1",
        a: r#""visual,red""#,
        b: r#"("visual,red", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1,red",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid assets=visual|bidx=1,red: $B""#,
        ..D
    },
    // Band indexes nobody can read.
    Pin {
        q: "assets=visual|bidx=",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=x: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1,x",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid assets=visual|bidx=1,x: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x,1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid assets=visual|bidx=x,1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1,",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid assets=visual|bidx=1,: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=,1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid assets=visual|bidx=,1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1,,2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        err: r#""invalid assets=visual|bidx=1,,2: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=0",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=0: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=0,1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid assets=visual|bidx=0,1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=-1",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=-1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1.0",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=1.0: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1.5",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=1.5: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=65535",
        a: r#""visual""#,
        b: r#"("visual", [65535])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=65536",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=65536: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=99999999999999999999",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=99999999999999999999: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=%2B1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=+1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1e1",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=1e1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=0x1",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=0x1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1_0",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=1_0: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1=2",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=1=2: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x|bidx=y",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=x|bidx=y: $B", "invalid assets=visual|bidx=x|bidx=y: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x,y,z",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=x,y,z: $B", "invalid assets=visual|bidx=x,y,z: $B", "invalid assets=visual|bidx=x,y,z: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|indexes=x",
        a: r#""visual""#,
        err: r#""invalid assets=visual|indexes=x: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|indexes=0",
        a: r#""visual""#,
        err: r#""invalid assets=visual|indexes=0: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x&assets=red|bidx=y",
        a: r#""visual", "red""#,
        err: r#""invalid assets=visual|bidx=x: $B", "invalid assets=red|bidx=y: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x%20y",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=x y: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=%25",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=%: $B""#,
        ..D
    },
    // Space around things.
    Pin {
        q: "assets=visual|bidx=%201",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1%20",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1,%202",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1%20,2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1+,2",
        a: r#""visual""#,
        b: r#"("visual", [2])"#,
        err: r#""invalid assets=visual|bidx=1 ,2: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=%09",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=\t: $B""#,
        ..D
    },
    Pin {
        q: "assets=%20visual%20|bidx=1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual%20|bidx=1&assets=visual|bidx=2",
        a: r#""visual", "visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|%20bidx=1",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx%20=1",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1%20|expression=b1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        e: r#"("visual", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=vis%20ual|bidx=1",
        a: r#""vis ual""#,
        b: r#"("vis ual", [1])"#,
        ..D
    },
    // Band math after a pipe.
    Pin {
        q: "assets=red|expression=b1*2",
        a: r#""red""#,
        e: r#"("red", "b1*2")"#,
        ..D
    },
    Pin {
        q: "assets=red%7Cexpression%3Db1*2",
        a: r#""red""#,
        e: r#"("red", "b1*2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1+b2",
        a: r#""red""#,
        e: r#"("red", "b1+b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1%2Bb2",
        a: r#""red""#,
        e: r#"("red", "b1+b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1%20%2B%20b2",
        a: r#""red""#,
        e: r#"("red", "b1 + b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1+%2B+b2",
        a: r#""red""#,
        e: r#"("red", "b1+++b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=(b1-b2)/(b1+b2)",
        a: r#""red""#,
        e: r#"("red", "(b1-b2)/(b1+b2)")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red|expression",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red|expression=%20",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red|expression=%20b1*2%20",
        a: r#""red""#,
        e: r#"("red", "b1*2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1;b2",
        a: r#""red""#,
        e: r#"("red", "b1;b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1,b2",
        a: r#""red""#,
        e: r#"("red", "b1,b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1=b2",
        a: r#""red""#,
        e: r#"("red", "b1=b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1%7Cb2",
        a: r#""red""#,
        e: r#"("red", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1|expression=b2",
        a: r#""red""#,
        e: r#"("red", "b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1|expression=",
        a: r#""red""#,
        e: r#"("red", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=|expression=b2",
        a: r#""red""#,
        e: r#"("red", "b2")"#,
        ..D
    },
    // Changed 2026-11-27: an asset asked for twice keeps the band math of each time, as rio-tiler reads each.
    Pin {
        q: "assets=red|expression=b1&assets=red|expression=b2",
        a: r#""red", "red""#,
        e: r#"("red", "b1"), ("red", "b2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1&assets=nir|expression=b1*2",
        a: r#""red", "nir""#,
        e: r#"("red", "b1"), ("nir", "b1*2")"#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1&assets=red",
        a: r#""red", "red""#,
        e: r#"("red", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=red|Expression=b1",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red|expr=b1",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red|expression=b1&expression=b1*3",
        a: r#""red""#,
        e: r#"("red", "b1")"#,
        ..D
    },
    // Both, in either order, and with what is not an option.
    Pin {
        q: "assets=visual|bidx=1,2|expression=b1/b2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        e: r#"("visual", "b1/b2")"#,
        ..D
    },
    Pin {
        q: "assets=visual|expression=b1/b2|bidx=1,2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        e: r#"("visual", "b1/b2")"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x|expression=b1",
        a: r#""visual""#,
        e: r#"("visual", "b1")"#,
        err: r#""invalid assets=visual|bidx=x|expression=b1: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|expression=b1|bidx=x",
        a: r#""visual""#,
        e: r#"("visual", "b1")"#,
        err: r#""invalid assets=visual|expression=b1|bidx=x: $B""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1&assets=visual|expression=b1",
        a: r#""visual", "visual""#,
        b: r#"("visual", [1])"#,
        e: r#"("visual", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=visual|nope=1",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|nope",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual||",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual||bidx=1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1|",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "assets=visual|nope=1|bidx=2|bands=x|expression=b1",
        a: r#""visual""#,
        b: r#"("visual", [2])"#,
        e: r#"("visual", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=visual|BIDX=1",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|bidxs=1",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|=1",
        a: r#""visual""#,
        ..D
    },
    Pin {
        q: "assets=visual|rescale=0,1",
        a: r#""visual""#,
        ..D
    },
    // No name.
    Pin {
        q: "assets=|bidx=1",
        ..D
    },
    Pin {
        q: "assets=%7Cbidx%3D1",
        ..D
    },
    Pin {
        q: "assets=|bidx=x",
        err: r#""invalid assets=|bidx=x: $B""#,
        ..D
    },
    Pin {
        q: "assets=|expression=b1",
        ..D
    },
    Pin {
        q: "assets=%20|bidx=1",
        ..D
    },
    Pin { q: "assets=|", ..D },
    Pin {
        q: "assets=||",
        ..D
    },
    Pin {
        q: "assets=|bidx=1&assets=red",
        a: r#""red""#,
        ..D
    },
    // `asset_bidx`.
    Pin {
        q: "asset_bidx=red|1",
        a: r#""red""#,
        b: r#"("red", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=red%7C1",
        a: r#""red""#,
        b: r#"("red", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|3,2,1",
        a: r#""visual""#,
        b: r#"("visual", [3, 2, 1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|1&asset_bidx=visual|2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|1&asset_bidx=red|1",
        a: r#""visual", "red""#,
        b: r#"("visual", [1]), ("red", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual",
        err: r#""invalid asset_bidx=visual: $F""#,
        ..D
    },
    Pin {
        q: "asset_bidx=",
        err: r#""invalid asset_bidx=: $F""#,
        ..D
    },
    Pin {
        q: "asset_bidx",
        ..D
    },
    Pin {
        q: "asset_bidx=visual|",
        a: r#""visual""#,
        err: r#""invalid asset_bidx=visual|: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=|1",
        ..D
    },
    Pin {
        q: "asset_bidx=|x",
        err: r#""invalid asset_bidx=|x: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=%20|1",
        ..D
    },
    Pin {
        q: "asset_bidx=visual|x",
        a: r#""visual""#,
        err: r#""invalid asset_bidx=visual|x: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|1,x,2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        err: r#""invalid asset_bidx=visual|1,x,2: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|0",
        a: r#""visual""#,
        err: r#""invalid asset_bidx=visual|0: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|-1",
        a: r#""visual""#,
        err: r#""invalid asset_bidx=visual|-1: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|1,",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        err: r#""invalid asset_bidx=visual|1,: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|%201%20,%202",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|+1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|%2B1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=%20visual%20|1",
        a: r#""visual""#,
        b: r#"("visual", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=vis+ual|1",
        a: r#""vis ual""#,
        b: r#"("vis ual", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|1|2",
        a: r#""visual""#,
        err: r#""invalid asset_bidx=visual|1|2: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|bidx=1",
        a: r#""visual""#,
        err: r#""invalid asset_bidx=visual|bidx=1: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual,red|1",
        a: r#""visual,red""#,
        b: r#"("visual,red", [1])"#,
        ..D
    },
    // The two together, in every order.
    Pin {
        q: "assets=red&asset_bidx=red|1",
        a: r#""red""#,
        b: r#"("red", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=red|1&assets=red",
        a: r#""red", "red""#,
        b: r#"("red", [1])"#,
        ..D
    },
    Pin {
        q: "assets=red&asset_bidx=nir|1",
        a: r#""red", "nir""#,
        b: r#"("nir", [1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=nir|1&assets=red",
        a: r#""nir", "red""#,
        b: r#"("nir", [1])"#,
        ..D
    },
    Pin {
        q: "assets=red,nir&asset_bidx=nir|1&asset_bidx=red|2",
        a: r#""red", "nir""#,
        b: r#"("nir", [1]), ("red", [2])"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=1&asset_bidx=visual|2",
        a: r#""visual""#,
        b: r#"("visual", [1, 2])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|2&assets=visual|bidx=1",
        a: r#""visual", "visual""#,
        b: r#"("visual", [2, 1])"#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|2&assets=visual|bidx=1&asset_bidx=visual|3",
        a: r#""visual", "visual""#,
        b: r#"("visual", [2, 1, 3])"#,
        ..D
    },
    Pin {
        q: "assets=visual|expression=b1&asset_bidx=visual|2",
        a: r#""visual""#,
        b: r#"("visual", [2])"#,
        e: r#"("visual", "b1")"#,
        ..D
    },
    Pin {
        q: "assets=visual|bidx=x&asset_bidx=visual|y",
        a: r#""visual""#,
        err: r#""invalid assets=visual|bidx=x: $B", "invalid asset_bidx=visual|y: $A""#,
        ..D
    },
    Pin {
        q: "asset_bidx=visual|y&assets=visual|bidx=x",
        a: r#""visual", "visual""#,
        err: r#""invalid asset_bidx=visual|y: $A", "invalid assets=visual|bidx=x: $B""#,
        ..D
    },
    Pin {
        q: "assets=%20red&asset_bidx=red|1",
        a: r#"" red", "red""#,
        b: r#"("red", [1])"#,
        ..D
    },
    Pin {
        q: "assets=red%20|bidx=1&asset_bidx=red|2",
        a: r#""red""#,
        b: r#"("red", [1, 2])"#,
        ..D
    },
    // Beside the rest of a request.
    Pin {
        q: "url=item.json&assets=visual|bidx=3,2,1&bidx=1",
        a: r#""visual""#,
        b: r#"("visual", [3, 2, 1])"#,
        tb: "1",
        ..D
    },
    Pin {
        q: "bidx=2&assets=visual|bidx=x&nodata=oops",
        a: r#""visual""#,
        tb: "2",
        err: r#""invalid assets=visual|bidx=x: $B", "invalid nodata=oops: expected a number, nan, inf, or -inf""#,
        ..D
    },
    Pin {
        q: "nodata=oops&assets=visual|bidx=x&asset_bidx=red",
        a: r#""visual""#,
        err: r#""invalid nodata=oops: expected a number, nan, inf, or -inf", "invalid assets=visual|bidx=x: $B", "invalid asset_bidx=red: $F""#,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=true",
        a: r#""red""#,
        ab: true,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=TRUE",
        a: r#""red""#,
        ab: true,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=1",
        a: r#""red""#,
        ab: true,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=yes",
        a: r#""red""#,
        ab: true,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=false",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=true&asset_as_band=no",
        a: r#""red""#,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=perhaps",
        a: r#""red""#,
        err: r#""invalid asset_as_band=perhaps: expected boolean""#,
        ..D
    },
    Pin {
        q: "assets=red&asset_as_band=",
        a: r#""red""#,
        err: r#""invalid asset_as_band=: expected boolean""#,
        ..D
    },
    Pin {
        q: "assets=red|bidx=1&assets=nir|bidx=1&asset_as_band=true&rescale=0,3000",
        a: r#""red", "nir""#,
        b: r#"("red", [1]), ("nir", [1])"#,
        ab: true,
        ..D
    },
    Pin {
        q: "assets=B04|expression=b1*0.0001&assets=B08|bidx=1&asset_bidx=B03|1&assets=B02,B01&assets=B04|indexes=2",
        a: r#""B04", "B08", "B03", "B02", "B01", "B04""#,
        b: r#"("B08", [1]), ("B03", [1]), ("B04", [2])"#,
        e: r#"("B04", "b1*0.0001")"#,
        ..D
    },
    Pin {
        q: "Assets=red",
        ..D
    },
    Pin {
        q: "assets[]=red",
        ..D
    },
    Pin {
        q: "&&assets=red&&",
        a: r#""red""#,
        ..D
    },
];

#[test]
fn asset_parameters_are_read_as_they_always_were() {
    assert_eq!(PINS.len(), 180);
    for pin in PINS {
        assert_eq!(seen(pin.q), pin.expected(), "{}", pin.q);
    }
}

#[test]
fn a_query_without_asset_parameters_leaves_their_fields_empty() {
    for query in [
        Some(""),
        Some("url=a.tif"),
        Some("url=a.tif&bidx=1,2&rescale=0,1&expression=b1%2Bb2"),
        Some("bidx=x"),
        None,
    ] {
        let pq = parse_query(query);
        assert!(
            pq.assets.is_empty() && pq.asset_bidx.is_empty() && pq.asset_exprs.is_empty(),
            "{query:?}"
        );
        assert!(!pq.asset_as_band, "{query:?}");
    }
}
