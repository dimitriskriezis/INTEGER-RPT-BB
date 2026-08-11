using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames, MathProgBase, MathOptInterface
gurobi_env = Gurobi.Env()

# function warmstart()
#     m1 = Model(Mosek.Optimizer)
#     set_attribute(m1, "QUIET", true)

#     m2 = Model(() -> Gurobi.Optimizer(gurobi_env))
#     set_optimizer_attribute(m2, "OutputFlag", 0)
#     @variable(m1, x1>=0)
#     @variable(m2, x2>=0)
#     @constraint(m1, x1 <= 5)
#     @constraint(m2, x2 <= 5)
#     @objective(m1, Max, x1)
#     @objective(m2, Max, x2)
#     optimize!(m1)
#     optimize!(m2)
# end
# warmstart()

function F(A, b, L, Jl, x)
    result = 0
    for l in 0:L-1
        max_term = -Inf
        for j in 1:Jl
            row = dot(A[:, l*Jl+j], x) + b[l*Jl+j]
            max_term = max(max_term, row)
        end
        result += max_term
    end
    return result
end

function generate_hyperplane_eigen(x_opt,X_opt)
    n_x = size(X_opt,1)
    Y = X_opt .- x_opt*x_opt'
    (λ,U) = eigen(Y)
    f = U[:,n_x]
    l = f'*x_opt
    return f, l
end

function calculate_mc_input(x,y,U)
    X = [x]
    for j in 1:size(y)[1]
        if y[j] == 0
            push!(X,x)
        else
            push!(X,U[:,j]/y[j])
        end
    end
    return X
end

function calculate_different_vectors(X,x)
    Y = x
    for i in 1:length(X)
        if norm(X[i] .- x) > 1e-3
            Y = hcat(Y,X[i])
        end
    end
    return Y
end


function temp_constraints(x, δ, integers, C, d)
    C = deepcopy(C)
    d = deepcopy(d)
    for i in integers
        if (x[i] > round(x[i]) - δ && x[i] < round(x[i]) + δ)
            vec_l = zeros(size(C, 2))
            vec_l[i] = 1
            C = vcat(C, vec_l')
            d = vcat(d, round(x[i]))
            
            vec_r = zeros(size(C, 2))
            vec_r[i] = -1
            C = vcat(C, vec_r')
            d = vcat(d, -round(x[i]))
        end
    end
    return C, d
end

function somewhat_integer(x, δ, integers)
    if all([(x[i] > round(x[i]) - δ && x[i] < round(x[i]) + δ) for i in integers])
        return true
    end
    return false
end

function branch(x_cur, X_cur, C, d, integers, δ)
    is_bin = 0
    if !somewhat_integer(x_cur, δ, integers) # if at least one variable not integer branch
        ind = argmax([abs(x_cur[i] - round(x_cur[i])) for i in integers])
        f = zeros(size(C, 2))
        f[ind] = 1
        f_r, l_r, f_l, l_l  = -f, - ceil(x_cur[ind]), f, floor(x_cur[ind])
        C_r, d_r, C_l, d_l = vcat(C,f_r'), vcat(d,l_r), vcat(C,f_l'), vcat(d,l_l)
        is_bin = 1
    else
        if is_mixed
            x_partial = x_cur[last(integers) + 1:length(x_cur)]
            X_partial = X_cur[last(integers) + 1:length(x_cur), last(integers) + 1:length(x_cur)]
            f_opt, l_opt = generate_hyperplane_eigen(x_partial,X_partial)
            f_opt = vcat(zeros(length(integers)), f_opt)
        else
            f_opt, l_opt = generate_hyperplane_eigen(x_cur,X_cur)
        end
        # f_opt, l_opt = generate_hyperplane_eigen(x_cur,X_cur)
        f_r, l_r, f_l, l_l  = f_opt, l_opt, -f_opt, -l_opt
        C_r, d_r, C_l, d_l = vcat(C,f_r'), vcat(d,l_r), vcat(C,f_l'), vcat(d,l_l)
    end
    return C_r, d_r, C_l, d_l, is_bin
end

##########################    X = X1   ################################
function solve_inner_x_somol_X1(x_0, y,A,b,Ct,dt)
    n = size(C,2)
    m1 = Model(() -> Gurobi.Optimizer(gurobi_env))
    # set_optimizer_attribute(m1, "OutputFlag", 0)
    @variable(m1, x[1:n]>=0)
    for j in 1:n
        JuMP.set_start_value(x[j], x_0[j])
    end
    @constraint(m1, Ct*x .<= dt)
    @objective(m1, Min, -x'*(A*y))
    optimize!(m1)
    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS
        return true, JuMP.value.(x)
    else
        return false, zeros(n)
    end
end

function solve_inner_y_somol(x,A,b,m,K)
    m1 = Model(() -> Gurobi.Optimizer(gurobi_env))
    set_optimizer_attribute(m1, "OutputFlag", 0)
    @variable(m1, y[1:m*K]>=0)
    for j in collect(1:m:m*K)
        @constraint(m1, sum(y[i] for i in j:j+m-1) == 1)
    end
    @objective(m1, Min, -x'*(A*y) - b'*y)
    optimize!(m1)
    return JuMP.value.(y)
end


function mc_somol_X1(x,A,b,C,d,m,K)
    y = solve_inner_y_somol(x,A,b,m,K)
    eps = 1
    while abs(eps) > 0.001
        Ub = -x'*A*y - b'*y
        res, x = solve_inner_x_somol_X1(x, y,A,b,C,d)
        if !res
            return x, Inf
        end
        y = solve_inner_y_somol(x,A,b,m,K)
        Ubx = -x'*(A*y) - b'*y
        eps = Ubx - Ub
    end
    x_mc, y_mc = x, y
    return x_mc, -x_mc'*(A*y_mc) - b'*y_mc
end

function somol_ub_x1(X, C, d, A, b, m, K, L, Jl, δ, integers, is_mixed)
    ub = Inf
    x_ub = zeros(size(C, 2))
    for xi in X
        if somewhat_integer(xi, δ, integers)
            x_bin = xi
        else
            x_temp = copy(xi)
            for i in integers
                x_temp[i] = round(xi[i])
            end
            x_bin = x_temp
        end
        if sum(C*x_bin .<= d) == size(d, 1) 
            if is_mixed
                C_temp, d_temp = temp_constraints(x_bin, δ, integers, C, d)
                x_ub_i, ub_i = mc_somol_X1(x_bin,A,b,C_temp,d_temp,m,K)
            else
                ub_i = - F(A, b, L, Jl, x_bin)
                x_ub_i = x_bin
            end
            if ub_i < ub
                ub = ub_i
                x_ub = x_ub_i
            end
            if is_mixed && ub < Inf
                return ub, x_ub
            end
        end
    end
    return ub, x_ub
end


function solve_rpt_relaxation_somol_X1(A,b,C,d,m,K,use_lmi, integers, is_binary)
    L,n = size(C)
    m1 = Model(Mosek.Optimizer)
    # set_attribute(m1, "QUIET", true)
    # m1 = Model(() -> Gurobi.Optimizer(gurobi_env))
    # set_optimizer_attribute(m1, "OutputFlag", 0)
    @variable(m1, x[1:n])
    @variable(m1, y[1:m*K])
    @variable(m1, X[1:n,1:n]>=0, Symmetric)
    @variable(m1, Y[1:m*K,1:m*K]>=0, Symmetric)
    @variable(m1, U[1:n,1:m*K]>=0)

    # if we are solving a binary problem
    if is_binary
        for i in integers
            @constraint(m1, x[i] == X[i,i])
            for j in integers
                if i != j
                    @constraint(m1, X[i, j] <= x[i])
                    @constraint(m1, X[i, j] <= x[j])
                    @constraint(m1, x[i] + x[j] - 1 <= X[i, j])
                end
            end
        end
    end

    @constraint(m1, [j in 1:n], C*X[:,j] .<= x[j]*d)
    @constraint(m1, [j in 1:m*K], C*U[:,j] .<= y[j]*d)
    @constraint(m1, d*x'*C' .+ C*x*d' .<= C*X*C' .+ d*d')
    for j in collect(1:m:m*K)
        @constraint(m1, sum(y[i] for i in j:j+m-1) == 1)
        @constraint(m1, sum(U[:,i] for i in j:j+m-1) .== x)
        @constraint(m1, sum(Y[:,i] for i in j:j+m-1) .== y)
    end

    if use_lmi
        @constraint(m1, [X  U x; U' Y y; x' y' 1] in PSDCone())
    end

    @objective(m1, Min, -tr(U*A') - b'*y)
    optimize!(m1)
    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS
        return true, JuMP.value.(x), JuMP.value.(y), JuMP.value.(X), JuMP.value.(Y), JuMP.value.(U), objective_value(m1)
    else
        return false, zeros(n), zeros(m*K), zeros(n,n), zeros(m*K,m*K), zeros(n,m*K), 1e6
    end
end


function solve_child_X1(UB, x_ub, A, b, C, d, m, K, use_lmi, integers, is_binary, is_mixed)
    res, x_lb, y_lb, X_lb, Y_lb, U_lb, lb = solve_rpt_relaxation_somol_X1(A,b,C,d,m,K,use_lmi, integers, is_binary)
    if res
        X = calculate_mc_input(x_lb,y_lb,U_lb)
        ub_i, x_ub_i = somol_ub_x1(X, C, d, A, b, m, K, L, Jl, δ, integers, is_mixed)
        if ub_i < UB
            UB = ub_i
            x_ub = x_ub_i
        end
    end
    return res, lb, x_lb, X_lb, UB, x_ub
end


function rpt_bb_somol_X1(A,b,C_init,d_init,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    n_int = Int64(size(C_init, 2))
    if is_mixed
        n_int = Int64(floor(n_int/2))
    end
    integers = [i for i in 1:n_int]
    t0_1 = time_ns()
    total_time = 0.0
    C, d = C_init, d_init
    
    # add binary constraints
    for i in integers
        if is_binary
            pvec = zeros(size(C, 2))
            pvec[i] = 1
            C = vcat(C, pvec')
            d = vcat(d, 1)
        end
        nvec = zeros(size(C, 2))
        nvec[i] = -1
        C = vcat(C, nvec')
        d = vcat(d, 0)
    end

    bin_hyper = 0
    eigen_hyper = 0
    #Root Node
    res_root, x_lb, y_lb, X_lb, Y_lb, U_lb, lb = solve_rpt_relaxation_somol_X1(A,b,C,d,m,K,use_lmi, integers, is_binary)
    X_root = calculate_mc_input(x_lb,y_lb,U_lb)
    # get mixed upperbound
    ub, x_ub = somol_ub_x1(X_root, C, d, A, b, m, K, L, Jl, δ, integers, is_mixed)
    x_cur, X_cur = x_lb, X_lb
    UB, LB = ub, lb
    nodes_list = []
    push!(nodes_list,[lb,x_lb, X_lb,C,d])

    while !isempty(nodes_list) && total_time <= 3600
        ind = argmin([nodes_list[i][1] for i in 1:length(nodes_list)])
        cur_node = nodes_list[ind]
        LB, x_cur, X_cur, C, d = cur_node
        deleteat!(nodes_list, ind)
        # println(LB, " ", UB)
        if UB - LB < δ
            println("here")
            break
        end

        
        C_r, d_r, C_l, d_l, is_bin = branch(x_cur, X_cur, C, d, integers, δ)
        bin_hyper += is_bin
        eigen_hyper += 1 - is_bin
        
        res_r, lb_r, x_lb_r, X_lb_r, UB, x_ub = solve_child_X1(UB, x_ub, A, b, C_r, d_r, m, K, use_lmi, integers, is_binary, is_mixed)
        res_l, lb_l, x_lb_l, X_lb_l, UB, x_ub = solve_child_X1(UB, x_ub, A, b, C_l, d_l, m, K, use_lmi, integers, is_binary, is_mixed)

        if res_r && lb_r <= UB + δ
            push!(nodes_list,[lb_r,x_lb_r, X_lb_r,C_r,d_r])
        end

        if res_l && lb_l <= UB + δ
            push!(nodes_list,[lb_l,x_lb_l, X_lb_l,C_l,d_l])
        end

        t0_2 = time_ns()
        total_time = (t0_2-t0_1)*10^(-9)
    end

    return x_cur, UB, bin_hyper, eigen_hyper
end


##########################    X = X2   ################################

function solve_rpt_relaxation_somol_X2(A,b,C,d,m,K,α,use_lmi, integers, is_binary)
    L,n = size(C)
    m1 = Model(Mosek.Optimizer)
    set_attribute(m1, "QUIET", true)
    @variable(m1, x[1:n])
    @variable(m1, y[1:m*K]>=0)
    @variable(m1, z[1:n])
    @variable(m1, X[1:n,1:n]>=0, Symmetric)
    @variable(m1, Y[1:m*K,1:m*K]>=0, Symmetric)
    @variable(m1, Z[1:n,1:n], Symmetric)
    @variable(m1, U[1:n,1:m*K]>=0)
    @variable(m1, V[1:n,1:n])
    @variable(m1, R[1:m*K,1:n])

    if is_binary
        for i in integers
            @constraint(m1, x[i] == X[i,i])
            for j in integers
                if i != j
                    @constraint(m1, X[i, j] <= x[i])
                    @constraint(m1, X[i, j] <= x[j])
                    @constraint(m1, x[i] + x[j] - 1 <= X[i, j])
                end
            end
        end
    end
    @constraint(m1, [i in 1:n], Z[i,i] >= 0)

    @constraint(m1, [j in 1:n], C*X[:,j] .<= x[j]*d)
    @constraint(m1, [j in 1:m*K], C*U[:,j] .<= y[j]*d)
    @constraint(m1, d*x'*C' .+ C*x*d' .<= C*X*C' .+ d*d')

    @constraint(m1, sum(z[i] for i in 1:n) <= 1)
    @constraint(m1, sum(V[:,i] for i in 1:n) .<= x)
    @constraint(m1, sum(R[:,i] for i in 1:n) .<= y)

    @constraint(m1, C*x .- C*sum(V[:,i] for i in 1:n) .<= (1-sum(z[i] for i in 1:n))*d)
    @constraint(m1, sum(sum(Z[i,j] for j in 1:n) for i in 1:n) - 2*sum(z[i] for i in 1:n) + 1 >= 0)
    @constraint(m1, [i in 1:n, j in 1:n], [X[i,j] - α*x[j], x[j], V[j,i]] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in 1:L], [d[j]*x[i]-α*d[j]-C[j,:]'*X[:,i]+α*C[j,:]'*x,
                                           d[j]-C[j,:]'*x,
                                           d[j]*z[i] - C[j,:]'*V[:,i]] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n], [x[i] - α - sum(V[i,j] for j in 1:n) + α*sum(z[j] for j in 1:n),
                                 1 - sum(z[j] for j in 1:n),
                                 z[i]-sum(Z[j,i] for j in 1:n)] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in i:n], [x[i]+x[j]-2*α,1,Z[i,j]] in MOI.ExponentialCone())

    for j in collect(1:m:m*K)
        @constraint(m1, sum(y[i] for i in j:j+m-1) == 1)
        @constraint(m1, sum(U[:,i] for i in j:j+m-1) .== x)
        @constraint(m1, sum(Y[:,i] for i in j:j+m-1) .== y)
        @constraint(m1, sum(R[i,:] for i in j:j+m-1) .== z)
    end

    @constraint(m1, [i in 1:n], [x[i] - α, 1, z[i]] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in 1:m*K], [U[i,j] - α*y[j], y[j], R[j,i]] in MOI.ExponentialCone())

    if use_lmi
        @constraint(m1, [X U V x; U' Y R y; V' R' Z z; x' y' z' 1] in PSDCone())
    end

    @objective(m1, Min, -tr(U*A') - b'*y)
    optimize!(m1)
    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS || termination_status(m1) == MOI.ITERATION_LIMIT
        return true, JuMP.value.(x), JuMP.value.(y), JuMP.value.(X), JuMP.value.(Y), JuMP.value.(U), objective_value(m1)
    else
        return false, zeros(n), zeros(m*K), zeros(n,n), zeros(m*K,m*K), zeros(n,m*K), 1e6
    end
end

function solve_inner_x_somol_X2(y,A,b,C,d,α)
    n = size(C,2)
    m1 = Model(Mosek.Optimizer)
    set_attribute(m1, "QUIET", true)
    @variable(m1, x[1:n]>=0)
    @variable(m1, z[1:n])
    @constraint(m1, C*x .<= d)
    @constraint(m1, [i in 1:n], [x[i] - α, 1, z[i]] in MOI.ExponentialCone())
    @constraint(m1, sum(z[j] for j in 1:n) <= 1)
    @objective(m1, Min, -x'*(A*y))
    optimize!(m1)
    return JuMP.value.(x)
end


function mc_somol_X2(x,A,b,C,d,m,K,α)
    y = solve_inner_y_somol(x,A,b,m,K)
    eps = 1
    while abs(eps) > 0.001
        Ub = -x'*A*y - b'*y
        x = solve_inner_x_somol_X2(y,A,b,C,d,α)
        y = solve_inner_y_somol(x,A,b,m,K)
        Ubx = -x'*(A*y) - b'*y
        eps = Ubx - Ub
    end
    x_mc, y_mc = x, y
    return x_mc, -x_mc'*(A*y_mc) - b'*y_mc
end

function somol_ub_x2(X, C, d, A, b, m, K, L, Jl, δ, α, integers, is_mixed)
    ub = Inf
    x_ub = zeros(size(C, 2))
    for xi in X
        if somewhat_integer(xi, δ, integers)
            x_bin = xi
        else
            x_temp = copy(xi)
            for i in integers
                x_temp[i] = round(xi[i])
            end
            x_bin = x_temp
        end
        if sum(C*x_bin .<= d) == size(d, 1) && log(sum(exp.(x_bin))) <= α
            if is_mixed
                C_temp, d_temp = temp_constraints(x_bin, δ, integers, C, d)
                x_ub_i, ub_i = mc_somol_X2(x_bin,A,b,C_temp,d_temp,m,K, α)
            else
                ub_i = - F(A, b, L, Jl, x_bin)
                x_ub_i = x_bin
            end
            if ub_i < ub
                ub = ub_i
                x_ub = x_ub_i
            end
            if is_mixed && ub < Inf
                return ub, x_ub
            end
        end
    end
    return ub, x_ub
end

function solve_child_X2(UB, x_ub, A, b, C, d, m, K, α, use_lmi, integers, is_binary, is_mixed)
    # Right child
    res, x_lb, y_lb, X_lb, Y_lb, U_lb, lb = solve_rpt_relaxation_somol_X2(A,b,C,d,m,K, α,use_lmi, integers, is_binary)
    # prune by infeasibity
    if res
        # (println"right ", lb)
        X = calculate_mc_input(x_lb,y_lb,U_lb)
        # Y = calculate_different_vectors(X,x_lb)
        ub_i, x_ub_i = somol_ub_x2(X, C, d, A, b, m, K, L, Jl, δ, α, integers, is_mixed)
        if ub_i < UB
            UB = ub_i
            x_ub = x_ub_i
        end
    end
    return res, lb, x_lb, X_lb, UB, x_ub
end

function rpt_bb_somol_X2(A,b,C_init,d_init,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    n_int = size(C_init, 2)
    if is_mixed
        n_int = Int64(floor(n_int/2))
    end
    integers = [i for i in 1:n_int]
    t0_1 = time_ns()
    total_time = 0.0
    C, d = C_init, d_init
    # add binary constraints

    for i in integers
        if is_binary
            pvec = zeros(size(C, 2))
            pvec[i] = 1
            C = vcat(C, pvec')
            d = vcat(d, 1)
        end
        nvec = zeros(size(C, 2))
        nvec[i] = -1
        C = vcat(C, nvec')
        d = vcat(d, 0)
    end

    bin_hyper = 0
    eigen_hyper = 0
    #Root Node
    res_root, x_lb, y_lb, X_lb, Y_lb, U_lb, lb = solve_rpt_relaxation_somol_X2(A,b,C,d,m,K, α,use_lmi, integers, is_binary)
    X_root = calculate_mc_input(x_lb,y_lb,U_lb)
    # get mixed upperbound
    ub, x_ub = somol_ub_x2(X_root, C, d, A, b, m, K, L, Jl, δ, α, integers, is_mixed)
    x_cur, X_cur = x_lb, X_lb
    UB, LB = ub, lb
    nodes_list = []
    push!(nodes_list,[lb,x_lb, X_lb,C,d])

    while !isempty(nodes_list) && total_time <= 3600
        ind = argmin([nodes_list[i][1] for i in 1:length(nodes_list)])
        cur_node = nodes_list[ind]
        LB, x_cur, X_cur, C, d = cur_node
        deleteat!(nodes_list, ind)
        # println(LB, " ", UB)

        if UB - LB < δ
            println("here")
            break
        end

        # choose branching type
        if somewhat_integer(x_cur, δ, integers) && !is_mixed
            continue
        end
        C_r, d_r, C_l, d_l, is_bin = branch(x_cur, X_cur, C, d, integers, δ)
        bin_hyper += is_bin
        eigen_hyper += 1 - is_bin
        
        res_r, lb_r, x_lb_r, X_lb_r, UB, x_ub = solve_child_X2(UB, x_ub, A, b, C_r, d_r, m, K, α, use_lmi, integers, is_binary, is_mixed)
        res_l, lb_l, x_lb_l, X_lb_l, UB, x_ub = solve_child_X2(UB, x_ub, A, b, C_l, d_l, m, K, α, use_lmi, integers, is_binary, is_mixed)


        if res_l && lb_l <= UB + δ
            push!(nodes_list,[lb_l,x_lb_l, X_lb_l,C_l,d_l])
        end

        if res_r && lb_r <= UB + δ
            push!(nodes_list,[lb_r,x_lb_r, X_lb_r,C_r,d_r])
        end

        t0_2 = time_ns()
        total_time = (t0_2-t0_1)*10^(-9)
    end
    
    # display(x_cur)
    # println(UB)
    # println(gen_hyper)
    # println(total_time)
    # println("Number of binary branchings: ", bin_hyper)
    # println("Number of eigenvector branchings: ", eigen_hyper)
    # println(size(nodes_list))
    # println([(elt[1], (UB - elt[1])/UB, elt[2], elt[3]) for elt in feasible_results])
    return x_cur, UB, bin_hyper, eigen_hyper
end

######################     Experiments      ########################

δ = 1e-4
use_lmi = false
is_binary = true
is_mixed = true

run_rptbb_x1 = true
run_rptbb_x2 = false
run_rptbb_x3 = false

obj_vals_total = []
times_total = []
tree_depths_total = []
eigen_depths_total = []
# instance 1
n, L, m, K, α, c, M = 5, 5, 5, 1, 3, 6, 100
A = CSV.read("../Data/SOMOL/RPTproblem1.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = zeros(size(A)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
L = 1
Jl = 5

if run_rptbb_x1
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end

if run_rptbb_x1 || run_rptbb_x2
    total_time = (t2-t1)*10^(-9)
    println(-obj_opt, " ",  total_time)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(tree_depths_total, depth)
    push!(eigen_depths_total, eigen_depth)
end

exit()
# instance 1a
run_rptbb_x1a = false
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem1aAA.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
times, obj_vals, bin_depths, eigen_depths = [], [], [], []
i = 1
while i < 5*n && (run_rptbb_x1a || run_rptbb_x2a)
    A = A_mat[:,i:i+n-1]
    if run_rptbb_x1a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj_opt)
    push!(bin_depths,bin_depth)
    push!(eigen_depths,eigen_depth)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a

    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(tree_depths_total, mean(bin_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end


# instance 2
run_rptbb_x1 = true
run_rptbb_x2 = false
run_rptbb_x3 = false
n, L, m, K, α, c, M = 5, 5, 5, 10, 3, 6, 100
A = CSV.read("../Data/SOMOL/RPTproblem2.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = zeros(size(A)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
L = 10
Jl = 5

if run_rptbb_x1
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end

if run_rptbb_x1 || run_rptbb_x2
    total_time = (t2-t1)*10^(-9)
    println(-obj_opt, " ", total_time)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(tree_depths_total, depth)
    push!(eigen_depths_total, eigen_depth)
end

# instance 2a
run_rptbb_x1a = false
run_rptbb_x2a = false

A_mat = CSV.read("../Data/SOMOL/RPTproblem2aAA.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
b = zeros(size(A_mat)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
times, obj_vals, bin_depths, eigen_depths = [], [], [], []
i = 1
while i < 5*n && (run_rptbb_x1a || run_rptbb_x2a)
    A = A_mat[:,i:i+n-1]
    if run_rptbb_x1a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj_opt)
    push!(bin_depths,bin_depth)
    push!(eigen_depths,eigen_depth)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(tree_depths_total, mean(bin_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end
# instance 3
run_rptbb_x1 = true
run_rptbb_x2 = false
run_rptbb_x3 = false
n, L, m, K, α, c, M = 20, 5, 10, 10, 11, 25, 1000
A = CSV.read("../Data/SOMOL/RPTproblem3.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = zeros(size(A)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
L = 10
Jl = 10
if run_rptbb_x1
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x3
    t1 = time_ns()
    x_opt, obj_opt, depth = rpt_bb_somol_X3(A',b,C,d,c,m,K,δ,use_lmi)
    t2 = time_ns()
end

if run_rptbb_x1 || run_rptbb_x2
    total_time = (t2-t1)*10^(-9)
    println(-obj_opt, " ", total_time)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(tree_depths_total, depth)
    push!(eigen_depths_total, eigen_depth)
end

# instance 3a
run_rptbb_x1a = false
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem3aAA.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
times, obj_vals, bin_depths, eigen_depths = [], [], [], []
i = 1
while i < 5*n && (run_rptbb_x1a || run_rptbb_x2a)
    A = A_mat[:,i:i+n-1]
    if run_rptbb_x1a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj_opt)
    push!(bin_depths,bin_depth)
    push!(eigen_depths,eigen_depth)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(tree_depths_total, mean(bin_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end
# instance 4

run_rptbb_x1 = true
run_rptbb_x2 = false
run_rptbb_x3 = false

n, L, m, K, α, c, M = 10, 10, 5, 2, 3, 7, 1000
A = CSV.read("../Data/SOMOL/RPTproblem7A.csv", DataFrame, header=false)
b = CSV.read("../Data/SOMOL/RPTproblem7b.csv", DataFrame, header=false)
C = CSV.read("../Data/SOMOL/RPTproblem7matrixD.csv", DataFrame, header=false)
d = CSV.read("../Data/SOMOL/RPTproblem7D.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = [b[i,1] for i in 1:10]
C = Matrix(C[:,:])
d = [d[i,1] for i in 1:10]
L = 2
Jl = 5
if run_rptbb_x1
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x3
    t1 = time_ns()
    x_opt, obj_opt, depth = rpt_bb_somol_X3(A',b,C,d,c,m,K,δ,use_lmi)
    t2 = time_ns()
end

if run_rptbb_x1 || run_rptbb_x2
    total_time = (t2-t1)*10^(-9)
    println(-obj_opt, " ", total_time)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(tree_depths_total, depth)
    push!(eigen_depths_total, eigen_depth)
end

# instance 4a
run_rptbb_x1a = false
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem7aAA.csv", DataFrame, header=false)
b_mat = CSV.read("../Data/SOMOL/RPTproblem7abb.csv", DataFrame, header=false)
C_mat = CSV.read("../Data/SOMOL/RPTproblem7aDD.csv", DataFrame, header=false)
d_mat = CSV.read("../Data/SOMOL/RPTproblem7addvector.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
b_mat = Matrix(b_mat[:,:])
C_mat = Matrix(C_mat[:,:])
d_mat = Matrix(d_mat[:,:])
times, obj_vals, bin_depths, eigen_depths = [], [], [], []
i = 1
while i < 5*n && (run_rptbb_x1a || run_rptbb_x2a)
    A = A_mat[:,i:i+n-1]
    if run_rptbb_x1a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj_opt)
    push!(bin_depths,bin_depth)
    push!(eigen_depths,eigen_depth)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(tree_depths_total, mean(bin_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end

run_rptbb_x1 = true
run_rptbb_x2 = false
run_rptbb_x3 = false
# instance 5
n, L, m, K, α, c, M = 20, 10, 10, 10, 5, 30, 1000
C1 = [-3,7,0,-5,1,1,0,2,-1,1]
C2 = [7,0,-5,1,1,0,2,-1,-1,1]
C3 = [0,-5,1,1,0,2,-1,-1,-9,1]
C4 = [-5,1,1,0,2,-1,-1,-9,3,1]
C5 = [1,1,0,2,-1,-1,-9,3,5,1]
C6 = [1,0,2,-1,-1,-9,3,5,0,1]
C7 = [0,2,-1,-1,-9,3,5,0,0,1]
C8 = [2,-1,-1,-9,3,5,0,0,1,1]
C9 = [-1,-1,-9,3,5,0,0,1,7,1]
C10 = [-1,-9,3,5,0,0,1,7,-7,1]
C11 = [-9,3,5,0,0,1,7,-7,4,1]
C12 = [3,5,0,0,1,7,-7,-4,-6,1]
C13 = [5,0,0,1,7,-7,-4,-6,-3,1]
C14 = [0,0,1,7,-7,-4,-6,-3,7,1]
C15 = [0,1,7,-7,-4,-6,-3,7,0,1]
C16 = [1,7,-7,-4,-6,-3,7,0,-5,1]
C17 = [7,-7,-4,-6,-3,7,0,-5,1,1]
C18 = [-7,-4,-6,-3,7,0,-5,1,1,1]
C19 = [-4,-6,-3,7,0,-5,1,1,0,1]
C20 = [-6,-3,7,0,-5,1,1,0,2,1]
C = hcat(C1,C2,C3,C4,C5,C6,C7,C8,C9,C10,C11,C12,C13,C14,C15,C16,C17,C18,C19,C20)
d = [-5,2,-1,-3,5,4,-1,0,9,40]
A = CSV.read("../Data/SOMOL/RPTproblem11A.csv", DataFrame, header=false)
b = CSV.read("../Data/SOMOL/RPTproblem11b.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = [b[i,1] for i in 1:size(b)[1]]
L = 10
Jl = 10
if run_rptbb_x1
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    x_opt, obj_opt, depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
    t2 = time_ns()
end

if run_rptbb_x1 || run_rptbb_x2
    total_time = (t2-t1)*10^(-9)
    println(-obj_opt, " ",  total_time)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(tree_depths_total, depth)
    push!(eigen_depths_total, eigen_depth)
end


# instance 5a
run_rptbb_x1a = false
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem11aAA.csv", DataFrame, header=false)
b_mat = CSV.read("../Data/SOMOL/RPTproblem11abb.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
b_mat = Matrix(b_mat[:,:])
times, obj_vals, bin_depths, eigen_depths = [], [], [], []
i = 1
while i < 5*n && (run_rptbb_x1a || run_rptbb_x2a)
    A = A_mat[:,i:i+n-1]
    if run_rptbb_x1a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X1(A',b,C,d,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_somol_X2(A',b,C,d,α,m,K,δ,use_lmi, L, Jl, is_binary, is_mixed)
        t2 = time_ns()
    end
    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj_opt)
    push!(bin_depths,bin_depth)
    push!(eigen_depths,eigen_depth)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(tree_depths_total, mean(bin_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end

results = DataFrame("Instance"=>1:length(obj_vals_total), "Obj_Val"=>obj_vals_total, "Time"=>times_total, "Bin Depth"=>tree_depths_total, "Eigen Depth"=>eigen_depths_total)
display(results)

# println(indxs)