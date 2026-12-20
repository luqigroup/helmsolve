# The reference values of tests/data/julia_*.npz: the Helmholtz matrix, the source operator
# and the data of the Gaussian-lens example (and of a small grid) from the Julia code
# https://github.com/luqigroup/SVGDADMMSampler.jl. Run from an
# empty folder with
#     julia --project=<path to SVGDADMMSampler.jl> julia_reference.jl
# then convert the raw arrays it writes with
#     python convert_julia_reference.py <that folder>
using SVGDADMMSampler, SparseArrays, LinearAlgebra, Random
BLAS.set_num_threads(1)
# Each array as raw little-endian bytes in <tag>/<name>.bin, with its type and shape in
# <tag>/manifest.txt (no package beyond the sampler's own environment is needed).
function save_raw(tag, arrays)
    mkpath(tag)
    open(joinpath(tag, "manifest.txt"), "w") do io
        for (name, a) in arrays
            a = a isa AbstractArray ? collect(a) : [a]
            T = eltype(a) <: Integer ? Int64 : Float64
            open(io2 -> write(io2, T.(a)), joinpath(tag, name * ".bin"), "w")
            println(io, name, " ", T, " ", join(size(a), ","))
        end
    end
end
function dump_case(tag, n, h, pml, freq, ns; contrast = 0.6)
    v_true = gaussian_lens_model(; n = n, background = 2.0, contrast = contrast,
                                 width_x = 0.25 * n[2] / 200 * h / 10, width_z = 0.5 * n[1] / 200 * h / 10,
                                 spacing_km = h / 1000)
    grid = PMLGrid(n, (h, h); pml = pml)
    stencil = optimal_stencil(grid_density_range(minimum(v_true), maximum(v_true), h, freq, freq)...)
    template = helmholtz_template(grid, stencil, PMLProfile(a0 = 1.79, f0 = 1.0), freq)
    acq = transmission_acquisition(grid; n_sources = ns, receiver_stride = 1)
    m_true = pad(grid, vec(velocity_to_slowness(v_true)))
    source = ricker_weight(freq, 6.0) .* Matrix{ComplexF64}(source_operator(acq))
    receiver = receiver_operator(acq)
    A = helmholtz_operator(template, m_true)
    F = factorize_helmholtz(A)
    U = solve_forward(F, source)
    d = receiver * U
    I, J, V = findnz(A)
    Is, Js, Vs = findnz(sparse(source))
    Ir, Jr, Vr = findnz(receiver)
    save_raw("$(tag)", Dict(
        "v_true" => v_true, "m_true" => m_true, "stencil" => [stencil.b, stencil.c, stencil.d, stencil.e],
        "A_i" => I, "A_j" => J, "A_re" => real.(V), "A_im" => imag.(V),
        "S_i" => Is, "S_j" => Js, "S_re" => real.(Vs), "S_im" => imag.(Vs),
        "R_i" => Ir, "R_j" => Jr, "R_v" => Vr,
        "d_re" => real.(d), "d_im" => imag.(d), "ne" => collect(grid.ne), "n" => collect(n),
        "cvec_re" => real.(template.cvec), "cvec_im" => imag.(template.cvec)))
    println(tag, ": grid ", grid, " stencil ", stencil, " max|d| ", maximum(abs, d))
end
dump_case("small", (40, 48), 25.0, 8, 4.0, 7)
dump_case("lens", (200, 200), 10.0, 20, 4.0, 50)
