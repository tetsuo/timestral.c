use timestral::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: forecast MODEL_DIR")?;
    let model = Model::load(path)?;
    let steps = model.forecast(&[10., 12., 11., 13., 12.], 3)?;
    println!("median p10 p90");
    for step in steps {
        println!("{} {} {}", step[10], step[2], step[18]);
    }
    Ok(())
}
