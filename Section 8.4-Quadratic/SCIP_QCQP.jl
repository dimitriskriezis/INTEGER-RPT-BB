using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames
function solve_qcqp(C, d, P, q,r,quad_cons_data)
    L,n = size(C)
    m1 = Model(SCIP.Optimizer)
    set_optimizer_attribute(m1, "display/verblevel", 0)
    set_optimizer_attribute(m1, "limits/time", 3600)
    set_optimizer_attribute(m1, "limits/gap", 1e-4)
    @variable(m1, x[1:n]>=0)

    mid = Int64(floor(n/2))
    for i in 1:mid
        set_integer(x[i])
    end
    
    for i in 1:L
        @constraint(m1, sum(C[i, q] * x[q] for q in 1:n) <= d[i]) 
    end
 
    for k in quad_cons_data
        P1, q1, r1 = k[1], k[2], k[3]
        @constraint(m1, sum(P1[i, j] * x[i]*x[j] for i in 1:n for j in 1:n) 
                    + sum(q1[i]*x[i] for i in 1:n) 
                    + r1 <=0)
                
    end
    @objective(m1, Min, sum(P[i, j] * x[i]*x[j] for i in 1:n for j in 1:n)
                        + sum(q[i] * x[i] for i in 1:n)
                        + r)
    optimize!(m1)
    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS
        obj_val = objective_value(m1)
    elseif termination_status(m1) == MOI.TIME_LIMIT && has_values(m1)
        obj_val = objective_value(m1)
    else
        obj_val = 1e18
    end
    println(JuMP.value.(x))
    return obj_val

end

#####################    Experiments       #######################

δ = 1e-4

obj_vals_total = []
times_total = []
tree_depths_total = []

# # Problem 1
# n, L = 20, 10
# C1 = [-3,7,0,-5,1,1,0,2,-1,1]
# C2 = [7,0,-5,1,1,0,2,-1,-1,1]
# C3 = [0,-5,1,1,0,2,-1,-1,-9,1]
# C4 = [-5,1,1,0,2,-1,-1,-9,3,1]
# C5 = [1,1,0,2,-1,-1,-9,3,5,1]
# C6 = [1,0,2,-1,-1,-9,3,5,0,1]
# C7 = [0,2,-1,-1,-9,3,5,0,0,1]
# C8 =[2,-1,-1,-9,3,5,0,0,1,1]
# C9 = [-1,-1,-9,3,5,0,0,1,7,1]
# C10 = [-1,-9,3,5,0,0,1,7,-7,1]
# C11 = [-9,3,5,0,0,1,7,-7,-4,1]
# C12 = [3,5,0,0,1,7,-7,-4,-6,1]
# C13 = [5,0,0,1,7,-7,-4,-6,-3,1]
# C14 = [0,0,1,7,-7,-4,-6,-3,7,1]
# C15 = [0,1,7,-7,-4,-6,-3,7,0,1]
# C16 = [1,7,-7,-4,-6,-3,7,0,-5,1]
# C17 = [7,-7,-4,-6,-3,7,0,-5,1,1]
# C18 = [-7,-4,-6,-3,7,0,-5,1,1,1]
# C19 = [-4,-6,-3,7,0,-5,1,1,0,1]
# C20 = [-6,-3,7,0,-5,1,1,0,2,1]
# C_1 = hcat(C1,C2,C3,C4,C5,C6,C7,C8,C9,C10)
# C_2 = hcat(C11,C12,C13,C14,C15,C16,C17,C18,C19,C20)
# C = hcat(C_1,C_2)
# d = [-5,2,-1,-3,5,4,-1,0,9,40]
# C_init, d_init = C, d
# id_mat = zeros(n,n) + I
# P = -0.5*id_mat
# q = 2*ones(n)
# r = -2*n
# quad_cons_data = []
# binaries = [i for i in 1:n]
# # println("warmup")
# # solve_qcqp(C,d,P,q,r,quad_cons_data)
# # println("end_warmup")

# t1 = time_ns()
# problem1 = false
# if problem1
#     opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
#     t2 = time_ns()
#     total_time = (t2-t1)*10^(-9)
#     println(opt, " ",total_time)
# end
# push!(obj_vals_total, opt)
# push!(times_total, total_time)
# println(total_time)
# # Problem 2
# n, L = 20, 10
# C1 = [-3,7,0,-5,1,1,0,2,-1,1]
# C2 = [7,0,-5,1,1,0,2,-1,-1,1]
# C3 = [0,-5,1,1,0,2,-1,-1,-9,1]
# C4 = [-5,1,1,0,2,-1,-1,-9,3,1]
# C5 = [1,1,0,2,-1,-1,-9,3,5,1]
# C6 = [1,0,2,-1,-1,-9,3,5,0,1]
# C7 = [0,2,-1,-1,-9,3,5,0,0,1]
# C8 =[2,-1,-1,-9,3,5,0,0,1,1]
# C9 = [-1,-1,-9,3,5,0,0,1,7,1]
# C10 = [-1,-9,3,5,0,0,1,7,-7,1]
# C11 = [-9,3,5,0,0,1,7,-7,-4,1]
# C12 = [3,5,0,0,1,7,-7,-4,-6,1]
# C13 = [5,0,0,1,7,-7,-4,-6,-3,1]
# C14 = [0,0,1,7,-7,-4,-6,-3,7,1]
# C15 = [0,1,7,-7,-4,-6,-3,7,0,1]
# C16 = [1,7,-7,-4,-6,-3,7,0,-5,1]
# C17 = [7,-7,-4,-6,-3,7,0,-5,1,1]
# C18 = [-7,-4,-6,-3,7,0,-5,1,1,1]
# C19 = [-4,-6,-3,7,0,-5,1,1,0,1]
# C20 = [-6,-3,7,0,-5,1,1,0,2,1]
# C_1 = hcat(C1,C2,C3,C4,C5,C6,C7,C8,C9,C10)
# C_2 = hcat(C11,C12,C13,C14,C15,C16,C17,C18,C19,C20)
# C = hcat(C_1,C_2)
# d = [-5,2,-1,-3,5,4,-1,0,9,40]
# C_init, d_init = C, d
# id_mat = zeros(n,n) + I
# P = -0.5*id_mat
# q = -5*ones(n)
# r = -12.5*n
# quad_cons_data = []
# t1 = time_ns()
# binaries = [i for i in 1:n]
# problem2 = false
# if problem2
#     opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
#     t2 = time_ns()
#     total_time = (t2-t1)*10^(-9)
#     println(opt, " ",total_time)
# end
# push!(obj_vals_total, opt)
# push!(times_total, total_time)
# # Problem 3
# C = CSV.read("../Data/QCQP/QCQP_P3_C.csv", DataFrame, header=false)
# d = CSV.read("../Data/QCQP/QCQP_P3_d.csv", DataFrame, header=false)
# P = CSV.read("../Data/QCQP/QCQP_P3_P.csv", DataFrame, header=false)
# q = CSV.read("../Data/QCQP/QCQP_P3_q.csv", DataFrame, header=false)
# C = Matrix(C[:,:])
# d = Vector(d[:,1])
# P = Matrix(P[:,:])
# q = Vector(q[:,1])
# L, n = size(C)
# r = 0
# quad_cons_data = []
# t1 = time_ns()
# binaries = [i for i in 1:n]
# problem3= false
# if problem3
#     opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
#     t2 = time_ns()
#     total_time = (t2-t1)*10^(-9)
#     println(opt, " ",total_time)
# end
# push!(obj_vals_total, opt)
# push!(times_total, total_time)
# # Problem 4
# C = CSV.read("../Data/QCQP/QCQP_P4_C.csv", DataFrame, header=false)
# d = CSV.read("../Data/QCQP/QCQP_P4_d.csv", DataFrame, header=false)
# P = CSV.read("../Data/QCQP/QCQP_P4_P.csv", DataFrame, header=false)
# q = CSV.read("../Data/QCQP/QCQP_P4_q.csv", DataFrame, header=false)
# C = Matrix(C[:,:])
# d = Vector(d[:,1])
# P = Matrix(P[:,:])
# q = Vector(q[:,1])
# r = 0
# quad_cons_data = []
# L, n = size(C)
# binaries = [i for i in 1:n]
# problem4 = false
# if problem4
#     t1 = time_ns()
#     opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
#     t2 = time_ns()
#     total_time = (t2-t1)*10^(-9)
#     println(opt, " ",total_time)
# end
# push!(obj_vals_total, opt)
# push!(times_total, total_time)
# Problem 5
C = CSV.read("../Data/QCQP/QCQP_P5_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P5_d.csv", DataFrame, header=false)
P = CSV.read("../Data/QCQP/QCQP_P5_P.csv", DataFrame, header=false)
q = CSV.read("../Data/QCQP/QCQP_P5_q.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P = Matrix(P[:,:])
q = Vector(q[:,1])
r = 0
quad_cons_data = []
L, n = size(C)
t1 = time_ns()
problem5 = true
if problem5
    opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    println(opt, " ",total_time)
end
push!(obj_vals_total, opt)
push!(times_total, total_time)
exit()
# Problem 6
n, m = 8, 4
C = CSV.read("../Data/QCQP/QCQP_P6_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P6_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P6_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P6_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P6_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,i*n+1:(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem6 = false
if problem6
    t1 = time_ns()
    opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    println(opt, " ",total_time)
end
push!(obj_vals_total, opt)
push!(times_total, total_time)
# Problem 7
n, m = 12, 6
C = CSV.read("../Data/QCQP/QCQP_P7_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P7_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P7_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P7_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P7_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem7 = false
if problem7
    t1 = time_ns()
    opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    println(opt, " ",total_time)
end
push!(obj_vals_total, opt)
push!(times_total, total_time)
# Problem 8
n, m = 16, 8
C = CSV.read("../Data/QCQP/QCQP_P8_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P8_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P8_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P8_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P8_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem8 = false
if problem8
    t1 = time_ns()
    opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    println(opt, " ",total_time)
end

push!(obj_vals_total, opt)
push!(times_total, total_time)
# Problem 9
n, m = 30, 15
C = CSV.read("../Data/QCQP/QCQP_P9_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P9_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P9_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P9_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P9_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem9 = false
if problem9
    t1 = time_ns()
    opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    println(opt, " ",total_time)
end
push!(obj_vals_total, opt)
push!(times_total, total_time)
# Problem 10
n, m = 40, 20
C = CSV.read("../Data/QCQP/QCQP_P10_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P10_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P10_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P10_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P10_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem10 = false 
if problem10
    t1 = time_ns()
    opt = solve_qcqp(C,d,P,q,r,quad_cons_data)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    println(opt, " ",total_time)
end
push!(obj_vals_total, opt)
push!(times_total, total_time)
results = DataFrame("Instance"=>1:size(obj_vals_total, 1), "Obj_Val"=>obj_vals_total, "Times"=>times_total)

display(results)



                    
