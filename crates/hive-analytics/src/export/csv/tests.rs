use super::*;

#[test]
fn format_csv_field_neutralizes_formulas_and_applies_rfc4180_quoting() {
    // Normal identifiers remain untouched.
    assert_eq!(format_csv_field("ligand"), "ligand");
    assert_eq!(format_csv_field("monomer"), "monomer");
    assert_eq!(
        format_csv_field("thermodynamics.temperature"),
        "thermodynamics.temperature"
    );
    assert_eq!(format_csv_field(""), "");

    // Formula trigger characters at start are prefixed with single quote.
    assert_eq!(format_csv_field("=1+1"), "'=1+1");
    assert_eq!(format_csv_field("+1+1"), "'+1+1");
    assert_eq!(format_csv_field("-1+1"), "'-1+1");
    assert_eq!(format_csv_field("@SUM(A1)"), "'@SUM(A1)");
    assert_eq!(format_csv_field("\t=1+1"), "'\t=1+1");
    assert_eq!(format_csv_field("\r=1+1"), "\"'\r=1+1\"");
    assert_eq!(format_csv_field("\rfoo"), "\"'\rfoo\"");

    // Leading whitespace before a formula trigger is also neutralized.
    assert_eq!(format_csv_field("  =2+2"), "'  =2+2");
    assert_eq!(format_csv_field(" +cmd"), "' +cmd");
    assert_eq!(format_csv_field("\n=2+2"), "\"'\n=2+2\"");

    // RFC 4180 quoting for commas, quotes, newlines, and carriage returns.
    assert_eq!(
        format_csv_field("particles.a,+1+1.radius"),
        "\"particles.a,+1+1.radius\""
    );
    assert_eq!(format_csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    assert_eq!(
        format_csv_field("thermodynamics.x,col2\n=2+2"),
        "\"thermodynamics.x,col2\n=2+2\""
    );

    // Combined formula trigger and RFC 4180 special characters.
    assert_eq!(format_csv_field("=1+1,\"a\"\nb"), "\"'=1+1,\"\"a\"\"\nb\"");
}

#[test]
fn sanitize_csv_header_blocks_leading_formula_triggers() {
    assert_eq!(sanitize_csv_header("ligand", "species_0"), "ligand");
    assert_eq!(sanitize_csv_header("Host-Guest", "pair_0"), "Host-Guest");
    assert_eq!(
        sanitize_csv_header("Heavy \"A\", 1", "species_0"),
        "Heavy_A_1"
    );
    assert_eq!(sanitize_csv_header("   ", "species_1"), "species_1");

    assert_eq!(sanitize_csv_header("=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("+1+1", "species_0"), "col_+1+1");
    assert_eq!(sanitize_csv_header("-1+1", "species_0"), "col_-1+1");
    assert_eq!(sanitize_csv_header("@SUM(A1)", "species_0"), "col_@SUM(A1)");
    assert_eq!(sanitize_csv_header("\t=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("\r=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("\"=1+1\"", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("'=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("=1+1-=1+1", "pair_0"), "col_=1+1-=1+1");
    assert_eq!(sanitize_csv_header("a,\n=2+2", "species_0"), "a_=2+2");
}
